import logging
import sys
import time
from typing import TYPE_CHECKING

import numpy as np

from . import utils
from .utils_c import em, sqp, tools

if TYPE_CHECKING:
    import torch

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


# ── Shared initialisation helpers (CPU/GPU agnostic) ─────────────────────────

def init_q_supervised(Q: np.ndarray, y: np.ndarray, K: int, eps: float = 1e-5) -> None:
    """
    Description:
    Initialises Q for labeled samples.  Labeled individuals (y > 0) get a
    near-one-hot Q row corresponding to their known ancestry
    (1 − eps on the assigned component, eps/(K−1) on all others).
    Unlabeled samples (y == 0) keep their random initialisation, which is
    then row-normalised.

    Args:
        Q (np.ndarray): Q matrix to initialise in-place (N x K).
        y (np.ndarray): Population assignment vector (N,), dtype int.
                        0 = unlabeled, 1..K = labeled population.
        K (int): Number of ancestral populations.
        eps (float): Small value for numerical stability.

    Returns:
        None: Q is updated in-place.
    """
    fill_minor = eps / max(K - 1, 1)
    for i, pop in enumerate(y):
        if pop > 0:
            Q[i, :] = fill_minor
            Q[i, pop - 1] = 1.0 - eps
    unlabeled = y == 0
    row_sums = Q[unlabeled].sum(axis=1, keepdims=True)
    Q[unlabeled] /= row_sums


def init_p_supervised(G: np.ndarray, y: np.ndarray, K: int, M: int, eps: float = 1e-5) -> np.ndarray:
    """
    Description:
    Initialises P from the labeled samples' genotype frequencies.
    For each population k (1..K), allele frequencies are computed from
    genotypes of samples labeled k.  Populations with no labeled samples
    receive uniform frequencies (0.5).

    Args:
        G (np.ndarray): Genotype matrix (M x N, uint8).  Missing coded as 3.
        y (np.ndarray): Population assignment vector (N,), dtype int.
        K (int): Number of ancestral populations.
        M (int): Number of SNPs.
        eps (float): Clipping bound for numerical stability.

    Returns:
        np.ndarray: Initialized P matrix (M x K, float64), clipped to [eps, 1−eps].
    """
    G = utils.ensure_packed(G, M)
    P = np.full((M, K), 0.5, dtype=np.float64)

    for k in range(K):
        idx = np.where(y == k + 1)[0]
        if len(idx) == 0:
            continue
        for start in range(0, M, 256):
            end = min(start + 256, M)
            G_k = tools.unpack_block(G, start, end)[:, idx].astype(np.float64)
            missing = G_k == 3
            G_k[missing] = 0.0
            counts = G_k.sum(axis=1)
            denom = 2.0 * (G_k.shape[1] - missing.sum(axis=1))
            valid = denom > 0
            P[start:end, k][valid] = counts[valid] / denom[valid]

    return P.clip(eps, 1.0 - eps)


def init_p_supervised_packed(G: "torch.Tensor", y: np.ndarray, K: int, M: int, eps: float = 1e-5) -> np.ndarray:
    """
    Initialises P from a 2-bit packed genotype matrix without materialising G unpacked.
    """
    G_np = G.numpy() if hasattr(G, "numpy") else G
    P = np.full((M, K), 0.5, dtype=np.float64)
    rows = np.arange(M, dtype=np.int64)
    packed_rows = rows >> 2
    shifts = ((rows & 3) << 1).astype(np.uint8)

    for k in range(K):
        idx = np.where(y == k + 1)[0]
        if len(idx) == 0:
            continue
        packed = G_np[packed_rows[:, None], idx]
        vals = (packed >> shifts[:, None]) & np.uint8(0x03)
        missing = vals == 3
        vals = vals.astype(np.float64, copy=False)
        vals[missing] = 0.0
        denom = 2.0 * (len(idx) - missing.sum(axis=1))
        valid = denom > 0
        P[valid, k] = vals.sum(axis=1)[valid] / denom[valid]

    return P.clip(eps, 1.0 - eps)


# ── CPU (numpy) implementation ────────────────────────────────────────────────

def _prepare_snap_cpu(y: np.ndarray, K: int, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray, float, float]:
    fill_minor = eps / max(K - 1, 1)
    anchor = 1.0 - eps
    labeled_idx = np.flatnonzero(y > 0)
    labeled_cols = (y[labeled_idx] - 1).astype(np.intp, copy=False)
    return labeled_idx, labeled_cols, fill_minor, anchor


def _apply_snap_cpu(
    Q: np.ndarray,
    labeled_idx: np.ndarray,
    labeled_cols: np.ndarray,
    fill_minor: float,
    anchor: float,
) -> None:
    if len(labeled_idx) == 0:
        return
    Q[labeled_idx, :] = fill_minor
    Q[labeled_idx, labeled_cols] = anchor


def _snap_q_cpu(Q: np.ndarray, y: np.ndarray, K: int, eps: float = 1e-5) -> None:
    """
    Description:
    Snaps the Q rows of labeled samples back to their known near-one-hot
    ancestry after each Adam-EM update.  Unlabeled rows are left untouched.

    Args:
        Q (np.ndarray): Q matrix updated in-place (N x K).
        y (np.ndarray): Population assignment vector (N,), int.
        K (int): Number of ancestral populations.
        eps (float): Small value used to anchor labeled rows.

    Returns:
        None: Q is updated in-place.
    """
    labeled_idx, labeled_cols, fill_minor, anchor = _prepare_snap_cpu(y, K, eps)
    _apply_snap_cpu(Q, labeled_idx, labeled_cols, fill_minor, anchor)


def _supervised_adam_step_cpu(G: np.ndarray, P0: np.ndarray, Q0: np.ndarray, T: np.ndarray,
                            P1: np.ndarray, Q1: np.ndarray, q_bat: np.ndarray, K: int, M: int, N: int,
                            m_P: np.ndarray, v_P: np.ndarray, m_Q: np.ndarray, v_Q: np.ndarray,
                            t: list, lr: float, beta1: float, beta2: float, epsilon: float,
                            y: np.ndarray) -> None:
    """
    Description:
    Single Adam-EM step in supervised mode: updates both P and Q, then
    snaps labeled samples' Q rows back to their known one-hot ancestry.

    Args:
        G (np.ndarray): Genotype matrix (M x N, uint8).
        P0 (np.ndarray): Current P matrix (M x K). Updated via Adam.
        Q0 (np.ndarray): Current Q matrix (N x K). Updated via Adam + snap.
        T (np.ndarray): Temporary accumulator for Q terms (N x K).
        P1 (np.ndarray): Buffer for EM-updated P (M x K).
        Q1 (np.ndarray): Buffer for EM-updated Q (N x K).
        q_bat (np.ndarray): Per-sample genotype-count accumulator (N,).
        K (int): Number of ancestral populations.
        M (int): Number of SNPs.
        N (int): Number of samples.
        m_P (np.ndarray): First Adam moment for P.
        v_P (np.ndarray): Second Adam moment for P.
        m_Q (np.ndarray): First Adam moment for Q.
        v_Q (np.ndarray): Second Adam moment for Q.
        t (list): Single-element list holding the Adam time-step counter.
        lr (float): Learning rate.
        beta1 (float): Adam beta1.
        beta2 (float): Adam beta2.
        epsilon (float): Adam epsilon.
        y (np.ndarray): Population assignment vector (N,), int.

    Returns:
        None: P0 and Q0 are updated in-place.
    """
    em.P_step(G, P0, P1, Q0, T, q_bat, K, M, N)
    em.Q_step(Q0, Q1, T, q_bat, K, N)

    t_val = t[0] + 1
    em.adamUpdateP(P0, P1, m_P, v_P, lr, beta1, beta2, epsilon, t_val, M, K)
    em.adamUpdateQ(Q0, Q1, m_Q, v_Q, lr, beta1, beta2, epsilon, t_val, N, K)
    t[0] = t_val

    _snap_q_cpu(Q0, y, K)


def _supervised_em_step_cpu(G: np.ndarray, P0: np.ndarray, Q0: np.ndarray, T: np.ndarray,
                        P1: np.ndarray, Q1: np.ndarray, q_bat: np.ndarray,
                        K: int, M: int, N: int, y: np.ndarray) -> None:
    """
    Description:
    Plain EM step in supervised mode. Used for priming iterations before the
    main Adam-EM loop starts. Updates both P and Q, then snaps labeled rows.

    Args:
        G (np.ndarray): Genotype matrix (M x N, uint8).
        P0 (np.ndarray): Current P matrix (M x K). Updated in-place.
        Q0 (np.ndarray): Current Q matrix (N x K). Updated in-place.
        T (np.ndarray): Temporary accumulator for Q terms (N x K).
        P1 (np.ndarray): Buffer for EM-updated P (M x K).
        Q1 (np.ndarray): Buffer for EM-updated Q (N x K).
        q_bat (np.ndarray): Per-sample genotype-count accumulator (N,).
        K (int): Number of ancestral populations.
        M (int): Number of SNPs.
        N (int): Number of samples.
        y (np.ndarray): Population assignment vector (N,), int.

    Returns:
        None: P0 and Q0 are updated in-place.
    """
    em.P_step(G, P0, P1, Q0, T, q_bat, K, M, N)
    em.Q_step(Q0, Q1, T, q_bat, K, N)
    P0[:] = P1
    Q0[:] = Q1
    _snap_q_cpu(Q0, y, K)


def optimize_supervised(G: np.ndarray, P: np.ndarray, Q: np.ndarray, y: np.ndarray,
    lr: float, beta1: float, beta2: float, reg_adam: float,
    max_iter: int, check: int, K: int, M: int, N: int,
    lr_decay: float, min_lr: float, patience: int, tol_adam: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Description:
    Optimises P and Q in supervised mode using Adam-EM on the CPU (numpy path).
    Samples with known population assignments (y > 0) have their Q rows
    snapped back to a near-one-hot encoding after every update step,
    constraining the allele-frequency learning from the labeled data.

    Args:
        G (np.ndarray): Genotype matrix (M x N, uint8).
        P (np.ndarray): Initial P matrix (M x K, float64).
        Q (np.ndarray): Initial Q matrix (N x K, float64).
        y (np.ndarray): Population assignment vector (N,), int.
                        0 = unlabeled, 1..K = labeled population.
        lr (float): Adam learning rate.
        beta1 (float): Adam beta1.
        beta2 (float): Adam beta2.
        reg_adam (float): Adam epsilon.
        max_iter (int): Maximum iterations.
        check (int): Log-likelihood check frequency.
        K (int): Number of ancestral populations.
        M (int): Number of SNPs.
        N (int): Number of samples.
        lr_decay (float): Learning rate decay factor.
        min_lr (float): Minimum learning rate.
        patience (int): Patience before lr decay.
        tol_adam (float): Convergence tolerance.

    Returns:
        tuple[np.ndarray, np.ndarray]: Optimised (P, Q) matrices.
    """
    G = utils.ensure_packed(G, M)
    ws_bytes = em.em_workspace_bytes(M, N, K, False)
    try:
        m_P = np.zeros((M, K), dtype=np.float64)
        v_P = np.zeros((M, K), dtype=np.float64)
        m_Q = np.zeros((N, K), dtype=np.float64)
        v_Q = np.zeros((N, K), dtype=np.float64)

        T = np.empty((N, K), dtype=np.float64)
        inv_q_bat = np.empty(N, dtype=np.float64)
        P_best = np.empty_like(P)
        Q_best = np.empty_like(Q)
        P1 = np.empty((M, K), dtype=np.float64) if max_iter > 0 else None
        Q1 = np.empty((N, K), dtype=np.float64) if max_iter > 0 else None
        scratch = np.empty(ws_bytes, dtype=np.uint8)
    except MemoryError as exc:
        target_mult = 4 if max_iter > 0 else 3
        req_mb = (target_mult * (M + N) * K * 8 + N * 8 + ws_bytes) / (1024 ** 2)
        raise MemoryError(
            f"Out of memory allocating supervised Adam-EM CPU buffers (~{req_mb:.1f} MiB required for M={M}, N={N}, K={K})."
        ) from exc

    t_val = 0
    wait_lr = 0
    labeled_idx, labeled_cols, fill_minor, anchor = _prepare_snap_cpu(y, K)
    em.precompute_inv_q_bat_packed(G, inv_q_bat, M, N)

    log.info("    Performing priming iteration...")
    ts_p = time.time()
    em.em_step_inplace(G, P, Q, T, inv_q_bat, K, M, N, scratch)
    _apply_snap_cpu(Q, labeled_idx, labeled_cols, fill_minor, anchor)
    t_val += 1
    em.adam_em_step_inplace(
        G, P, Q, m_P, v_P, m_Q, v_Q, T, inv_q_bat,
        lr, beta1, beta2, reg_adam, t_val, K, M, N, scratch,
    )
    _apply_snap_cpu(Q, labeled_idx, labeled_cols, fill_minor, anchor)
    em.em_step_inplace(G, P, Q, T, inv_q_bat, K, M, N, scratch)
    _apply_snap_cpu(Q, labeled_idx, labeled_cols, fill_minor, anchor)
    log.info(f"    Priming done. ({time.time() - ts_p:.1f}s)\n")

    if max_iter > 0:
        L_best = em.em_targets_with_ll(G, P, P1, Q, Q1, T, inv_q_bat, K, M, N, scratch)
        have_targets = True
    else:
        L_best = tools.loglikelihood_packed(G.ctypes.data, M, N, P, Q)
        have_targets = False
    memoryview(P_best.ravel())[:] = memoryview(P.ravel())
    memoryview(Q_best.ravel())[:] = memoryview(Q.ravel())

    ts = time.time()
    for it in range(max_iter):
        t_val += 1
        if have_targets:
            em.adamUpdateP(P, P1, m_P, v_P, lr, beta1, beta2, reg_adam, t_val, M, K)
            em.adamUpdateQ(Q, Q1, m_Q, v_Q, lr, beta1, beta2, reg_adam, t_val, N, K)
            have_targets = False
        else:
            em.adam_em_step_inplace(
                G, P, Q, m_P, v_P, m_Q, v_Q, T, inv_q_bat,
                lr, beta1, beta2, reg_adam, t_val, K, M, N, scratch,
            )
        _apply_snap_cpu(Q, labeled_idx, labeled_cols, fill_minor, anchor)

        if (it + 1) % check == 0:
            if it + 1 < max_iter:
                L_cur = em.em_targets_with_ll(G, P, P1, Q, Q1, T, inv_q_bat, K, M, N, scratch)
                have_targets = True
            else:
                L_cur = tools.loglikelihood_packed(G.ctypes.data, M, N, P, Q)
            log.info(f"    Iteration {it + 1}, "
                     f"Log-likelihood: {L_cur:.1f}, "
                     f"Time: {time.time() - ts:.3f}s")
            ts = time.time()

            if L_cur > L_best + tol_adam:
                L_best = L_cur
                memoryview(P_best.ravel())[:] = memoryview(P.ravel())
                memoryview(Q_best.ravel())[:] = memoryview(Q.ravel())
                wait_lr = 0
            else:
                wait_lr += 1
                if wait_lr >= patience:
                    old_lr = lr
                    lr = max(lr * lr_decay, min_lr)
                    log.info(f"    Plateau ({wait_lr} checks). "
                            f"Reducing lr: {old_lr:.3e} → {lr:.3e}")
                    if lr <= min_lr:
                        log.info("    Convergence reached.")
                        break
                    wait_lr = 0

    log.info(f"\n    Final log-likelihood (supervised): {L_best:.1f}")
    return P_best, Q_best


# ── GPU (torch) implementation ────────────────────────────────────────────────

def _snap_q_gpu(Q: "torch.Tensor", y: np.ndarray, K: int, eps: float = 1e-5) -> None:
    """
    Description:
    GPU version of the Q-snapping step. Writes near-one-hot rows for labeled
    samples directly into the Q tensor on the device.

    Args:
        Q (torch.Tensor): Q tensor (N x K) on the target device. Updated in-place.
        y (np.ndarray): Population assignment vector (N,), int (on CPU).
        K (int): Number of ancestral populations.
        eps (float): Small value for anchoring labeled rows.

    Returns:
        None: Q is updated in-place.
    """
    import torch
    fill_minor = eps / max(K - 1, 1)
    device = Q.device
    dtype = Q.dtype

    labeled_idx = np.where(y > 0)[0]
    if len(labeled_idx) == 0:
        return

    # Build replacement rows on CPU, then move to device in one go
    rows = np.full((len(labeled_idx), K), fill_minor, dtype=np.float64)
    for r, i in enumerate(labeled_idx):
        rows[r, y[i] - 1] = 1.0 - eps

    rows_t = torch.tensor(rows, dtype=dtype, device=device)
    idx_t = torch.tensor(labeled_idx, dtype=torch.long, device=device)
    Q[idx_t] = rows_t


def optimize_supervised_gpu(
    G: "torch.Tensor",
    P: "torch.Tensor",
    Q: "torch.Tensor",
    y: np.ndarray,
    lr: float, beta1: float, beta2: float, reg_adam: float,
    max_iter: int, check: int, M: int,
    lr_decay: float, min_lr: float, patience: int, tol_adam: float,
    device: "torch.device", chunk_size: int, threads_per_block: int,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """
    Description:
    GPU (torch) supervised mode: optimises both P and Q via Adam-EM while
    snapping labeled samples' Q rows back to their known ancestry after
    every update.

    Args:
        G (torch.Tensor): Genotype tensor (packed or unpacked, on CPU or GPU).
        P (torch.Tensor): Initial allele-frequency tensor (M x K). Updated in-place.
        Q (torch.Tensor): Initial ancestry-proportion tensor (N x K). Updated in-place.
        y (np.ndarray): Population assignment vector (N,), int (on CPU).
                        0 = unlabeled, 1..K = labeled.
        lr (float): Adam learning rate.
        beta1 (float): Adam beta1.
        beta2 (float): Adam beta2.
        reg_adam (float): Adam epsilon.
        max_iter (int): Maximum iterations.
        check (int): Log-likelihood check frequency.
        M (int): Number of SNPs.
        lr_decay (float): Learning rate decay factor.
        min_lr (float): Minimum learning rate.
        patience (int): Patience before lr decay.
        tol_adam (float): Convergence tolerance.
        device (torch.device): Computation device.
        chunk_size (int): SNP chunk size for batched EM.
        threads_per_block (int): CUDA tuning parameter.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Optimised (P, Q) tensors.
    """
    from ..model.em_adam_gpu import EMAdamOptimizer

    N = Q.shape[0]
    dtype = utils.get_dtype(device)
    P = P.to(dtype)
    Q = Q.to(dtype)

    optimizer = EMAdamOptimizer(P.shape, Q.shape, lr, beta1, beta2, reg_adam, device)
    unpacker = utils.get_unpacker(device, threads_per_block)
    logl_calc = utils.get_logl_calculator(device)

    import torch
    K = Q.shape[1]
    eps = 1e-5
    labeled_idx = np.where(y > 0)[0]
    if len(labeled_idx) > 0:
        rows = np.full((len(labeled_idx), K), eps / max(K - 1, 1), dtype=np.float64)
        rows[np.arange(len(labeled_idx)), y[labeled_idx] - 1] = 1.0 - eps
        rows_t = torch.tensor(rows, dtype=Q.dtype, device=device)
        idx_t = torch.tensor(labeled_idx, dtype=torch.long, device=device)
    else:
        rows_t = idx_t = None

    def run_em_step() -> "tuple[torch.Tensor, torch.Tensor]":
        """
        Description:
        Runs one full EM step over all SNP chunks, accumulating P and Q
        sufficient statistics, and returns EM-updated (P_target, Q_target).

        Args:
            None.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: EM-updated (P_target, Q_target).
        """
        return optimizer.run_em_step(G, P, Q, M, chunk_size, unpacker)

    def supervised_step(P_target: "torch.Tensor", Q_target: "torch.Tensor") -> None:
        """
        Description:
        Applies one Adam update to P and Q using the EM targets, then snaps
        labeled samples' Q rows back to their known near-one-hot ancestry.

        Args:
            P_target (torch.Tensor): EM-updated P tensor used as the Adam target (M x K).
            Q_target (torch.Tensor): EM-updated Q tensor used as the Adam target (N x K).

        Returns:
            None: P and Q are updated in-place.
        """
        optimizer.step(P, Q, P_target, Q_target)
        if idx_t is not None:
            Q[idx_t] = rows_t

    # Priming
    ts_p = time.time()
    P_target, Q_target = run_em_step()
    supervised_step(P_target, Q_target)
    log.info(f"    Priming done. ({time.time() - ts_p:.1f}s)\n")

    L_best = logl_calc(G, P, Q, M, N, chunk_size, threads_per_block)
    P_best = P.clone()
    Q_best = Q.clone()
    wait_lr = 0
    ts = time.time()

    for it in range(max_iter):
        P_target, Q_target = run_em_step()
        supervised_step(P_target, Q_target)

        if (it + 1) % check == 0:
            L_cur = logl_calc(G, P, Q, M, N, chunk_size, threads_per_block)
            log.info(f"    Iteration {it + 1}, Log-likelihood: {L_cur:.1f}, Time: {time.time() - ts:.3f}s")
            ts = time.time()

            if L_cur > L_best + tol_adam:
                L_best = L_cur
                P_best.copy_(P)
                Q_best.copy_(Q)
                wait_lr = 0
            else:
                wait_lr += 1
                if wait_lr >= patience:
                    old_lr = optimizer.lr
                    optimizer.lr = max(optimizer.lr * lr_decay, min_lr)
                    log.info(f"    Plateau ({wait_lr} checks). Reducing lr: {old_lr:.3e} → {optimizer.lr:.3e}")
                    if optimizer.lr <= min_lr:
                        log.info("    Convergence reached.")
                        break
                    wait_lr = 0

    log.info(f"\n    Final log-likelihood (supervised): {L_best:.1f}")
    return P_best, Q_best


def optimize_supervised_original(G: np.ndarray, P: np.ndarray, Q: np.ndarray, y: np.ndarray,
                                 max_iter: int, K: int, M: int, N: int, tol: float,
                                 Q_hist: int, patience: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Description:
    Optimises P and Q in supervised mode using the original ADMIXTURE algorithm
    (SQP updates + ZAL QN acceleration) on the CPU.

    Args:
        G (np.ndarray): Genotype matrix (M x N, uint8).
        P (np.ndarray): Initial allele-frequency matrix (M x K). Updated in-place.
        Q (np.ndarray): Initial ancestry-proportion matrix (N x K). Updated in-place.
        y (np.ndarray): Population assignment vector (N,), int.
        max_iter (int): Maximum number of SQP + ZAL-QN iterations.
        K (int): Number of ancestral populations.
        M (int): Number of SNPs.
        N (int): Number of samples.
        tol (float): Convergence tolerance for log-likelihood improvement.
        Q_hist (int): ZAL-QN history depth.
        patience (int): Iterations without best log-likelihood improvement before stopping.

    Returns:
        tuple[np.ndarray, np.ndarray]: Optimised (P, Q) matrices.
    """
    G = utils.ensure_packed(G, M)
    from ..model.br_qn import (
        _allocate_pq_work_buffers,
        allocate_zal_history_buffers,
        q_hessian_block_size,
    )
    from .utils_c.cython.br_qn import qn_extrapolate_ZAL, update_UV_ZAL

    # 1. Precompute Vt matrix from SVD of ones(1, K)
    _, _, vt = np.linalg.svd(np.ones((1, K)), full_matrices=True)
    v_kk = np.ascontiguousarray(vt.T, dtype=np.float64)
    q_block = q_hessian_block_size(K)

    # 2. Allocate buffers (lazy best snapshot + clean OOM reporting)
    (
        PQ, P_cur, Q_cur, x_buf,
        PQ_next, P_next, Q_next, x_next_buf,
        PQ_next2, P_next2, Q_next2, x_next2_buf,
        PQ_qn, P_qn, Q_qn, x_qn,
    ) = _allocate_pq_work_buffers(P, Q, M, N, K)

    PQ_best = None
    P_best = Q_best = x_best = None

    # QN history buffers
    dim = (M + N) * K
    U, V, UtUmV_workspace, coeff_workspace, Q_hist = allocate_zal_history_buffers(
        M, N, K, Q_hist
    )

    # 3. Initialize log-likelihood
    ll_prev_iter = -float('inf')
    ll_best = -float("inf")
    best_in_cur = False
    wait = 0

    for it in range(1, max_iter + 1):
        it_start = time.time()

        # --- SQP Update 1: (P_cur, Q_cur) -> (P_next, Q_next) ---
        sqp.update_q_sqp(G, Q_cur, Q_next, P_cur, None, None, v_kk, M, N, K, q_block)
        _snap_q_cpu(Q_next, y, K)
        sqp.update_p_sqp(G, Q_next, P_cur, P_next, M, N, K)

        # --- SQP Update 2: (P_next, Q_next) -> (P_next2, Q_next2) ---
        sqp.update_q_sqp(G, Q_next, Q_next2, P_next, None, None, v_kk, M, N, K, q_block)
        _snap_q_cpu(Q_next2, y, K)
        sqp.update_p_sqp(G, Q_next2, P_next, P_next2, M, N, K)

        # --- ZAL QN acceleration (Zero-Copy) ---
        update_UV_ZAL(U, V, x_buf, x_next_buf, x_next2_buf, it, Q_hist, dim)

        n_cols = min(it, Q_hist)
        ok_qn = qn_extrapolate_ZAL(x_qn, x_next_buf, x_buf, U, V, n_cols, dim, UtUmV_workspace, coeff_workspace)

        if ok_qn:
            sqp.project_p_box(P_qn, M, K)
            sqp.project_q_simplex(Q_qn, N, K)
            _snap_q_cpu(Q_qn, y, K)
            ll_qn = tools.loglikelihood_packed(G.ctypes.data, M, N, P_qn, Q_qn)
            accept_qn = ll_qn > ll_prev_iter
        else:
            accept_qn = False
        ll_new = ll_qn if accept_qn else tools.loglikelihood_packed(G.ctypes.data, M, N, P_next2, Q_next2)

        best_before = ll_best
        if ll_new > ll_best:
            ll_best = ll_new
            best_in_cur = True
        elif best_in_cur:
            if PQ_best is None:
                PQ_best = np.empty_like(PQ)
                P_best, Q_best = PQ_best[:M], PQ_best[M:]
                x_best = PQ_best.ravel()
            PQ, PQ_best = PQ_best, PQ
            P_cur, P_best = P_best, P_cur
            Q_cur, Q_best = Q_best, Q_cur
            x_buf, x_best = x_best, x_buf
            best_in_cur = False

        if accept_qn:
            PQ, PQ_qn = PQ_qn, PQ
            P_cur, P_qn = P_qn, P_cur
            Q_cur, Q_qn = Q_qn, Q_cur
            x_buf, x_qn = x_qn, x_buf
        else:
            PQ, PQ_next2 = PQ_next2, PQ
            P_cur, P_next2 = P_next2, P_cur
            Q_cur, Q_next2 = Q_next2, Q_cur
            x_buf, x_next2_buf = x_next2_buf, x_buf

        if best_before != -float("inf") and ll_new <= best_before + tol:
            wait += 1
        else:
            wait = 0

        log.info(
            f"    Iteration {it}, "
            f"Log-likelihood: {ll_new:.1f}, "
            f"Time: {time.time() - it_start:.3f}s"
        )

        diff = ll_new - ll_prev_iter
        if abs(diff) < tol:
            log.info(f"    Converged at iteration {it}.")
            break
        if wait >= patience:
            log.info(f"    Converged at iteration {it} after {wait} iterations without improvement.")
            break

        ll_prev_iter = ll_new

    if best_in_cur or P_best is None:
        P_best, Q_best = P_cur, Q_cur

    log.info(f"\n    Final log-likelihood (supervised): {ll_best:.1f}")
    P[:] = P_best
    Q[:] = Q_best
    return P_best, Q_best


def optimize_supervised_original_gpu(G: "torch.Tensor", P: "torch.Tensor", Q: "torch.Tensor", y: np.ndarray,
                                     max_iter: int, K: int, M: int, N: int, tol: float, Q_hist: int,
                                     patience: int,
                                     device: "torch.device", chunk_size: int, threads_per_block: int) -> tuple["torch.Tensor", "torch.Tensor"]:
    """
    Description:
    Optimises P and Q in supervised mode using the original ADMIXTURE algorithm
    (SQP updates + ZAL QN acceleration) on the GPU.

    Args:
        G (torch.Tensor): Packed genotype tensor used by the CUDA kernels.
        P (torch.Tensor): Initial allele-frequency tensor (M x K). Updated in-place.
        Q (torch.Tensor): Initial ancestry-proportion tensor (N x K). Updated in-place.
        y (np.ndarray): Population assignment vector (N,), int.
        max_iter (int): Maximum number of SQP + ZAL-QN iterations.
        K (int): Number of ancestral populations.
        M (int): Number of SNPs.
        N (int): Number of samples.
        tol (float): Convergence tolerance for log-likelihood improvement.
        Q_hist (int): ZAL-QN history depth.
        patience (int): Iterations without best log-likelihood improvement before stopping.
        device (torch.device): CUDA device.
        chunk_size (int): SNP chunk size for batched GPU work.
        threads_per_block (int): CUDA tuning parameter.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Optimised (P, Q) tensors.
    """
    import torch

    from ..model.br_qn_gpu import (
        _flatten_PQ_gpu_inplace,
        _mapPQ_gpu,
        _unflatten_PQ_gpu,
        compute_grad_hess_P_gpu,
        compute_grad_hess_Q_gpu,
    )

    dtype = utils.get_dtype(device)

    # 1. Precompute Vt matrix from SVD of ones(1, K). Keep this on CPU first
    # so the MPS path never requests float64 linalg kernels on-device.
    ones_K = torch.ones((1, K), dtype=torch.float64)
    _, _, vt = torch.linalg.svd(ones_K, full_matrices=True)
    v_kk = vt.t().to(device=device, dtype=dtype).contiguous()

    # 2. Allocate buffers on GPU
    XtX_q = torch.zeros((N, K, K), dtype=dtype, device=device)
    Xtz_q = torch.zeros((N, K), dtype=dtype, device=device)
    XtX_p = torch.zeros((M, K, K), dtype=dtype, device=device)
    Xtz_p = torch.zeros((M, K), dtype=dtype, device=device)

    # QN history buffers
    dim = M * K + N * K
    U = torch.zeros((dim, Q_hist), dtype=dtype, device=device)
    V = torch.zeros((dim, Q_hist), dtype=dtype, device=device)
    UV_diff = torch.zeros((dim, Q_hist), dtype=dtype, device=device)
    P_qn = torch.empty_like(P)
    Q_qn = torch.empty_like(Q)

    # Pre-allocated buffers for ZAL QN acceleration
    x_qn = torch.empty(dim, dtype=dtype, device=device)
    x_buf = torch.empty(dim, dtype=dtype, device=device)
    x_next_buf = torch.empty(dim, dtype=dtype, device=device)
    x_next2_buf = torch.empty(dim, dtype=dtype, device=device)

    unpacker = utils.get_unpacker(device, threads_per_block)
    logl_calc = utils.get_logl_calculator(device)
    if device.type == "mps":
        from .utils_c import metal

        sqp_solve_q = metal.sqp_solve_q_mps
        sqp_solve_p = metal.sqp_solve_p_mps
    else:
        sqp_solve_q = torch.ops.sqp_kernel.sqp_solve_q_cuda
        sqp_solve_p = torch.ops.sqp_kernel.sqp_solve_p_cuda

    # --- Initialize log-likelihood ---
    ll_prev_iter = -float('inf')
    ll_best = -float("inf")
    wait = 0
    P_best = torch.empty_like(P)
    Q_best = torch.empty_like(Q)

    for it in range(1, max_iter + 1):
        it_start = time.time()

        # --- SQP Update 1: (P, Q) -> (P_next, Q_next) ---
        compute_grad_hess_Q_gpu(G, Q, P, XtX_q, Xtz_q, M, chunk_size, unpacker, dtype)
        Xtz_q.neg_()
        Q_next = sqp_solve_q(XtX_q, Xtz_q, Q, v_kk, N, K)
        _snap_q_gpu(Q_next, y, K)

        compute_grad_hess_P_gpu(G, Q_next, P, XtX_p, Xtz_p, M, chunk_size, unpacker, dtype)
        Xtz_p.neg_()
        P_next = sqp_solve_p(XtX_p, Xtz_p, P, M, K)

        # --- SQP Update 2: (P_next, Q_next) -> (P_next2, Q_next2) ---
        compute_grad_hess_Q_gpu(G, Q_next, P_next, XtX_q, Xtz_q, M, chunk_size, unpacker, dtype)
        Xtz_q.neg_()
        Q_next2 = sqp_solve_q(XtX_q, Xtz_q, Q_next, v_kk, N, K)
        _snap_q_gpu(Q_next2, y, K)

        compute_grad_hess_P_gpu(G, Q_next2, P_next, XtX_p, Xtz_p, M, chunk_size, unpacker, dtype)
        Xtz_p.neg_()
        P_next2 = sqp_solve_p(XtX_p, Xtz_p, P_next, M, K)

        # --- ZAL QN acceleration ---
        _flatten_PQ_gpu_inplace(P, Q, x_buf)
        _flatten_PQ_gpu_inplace(P_next, Q_next, x_next_buf)
        _flatten_PQ_gpu_inplace(P_next2, Q_next2, x_next2_buf)

        col = (it - 1) % Q_hist
        torch.sub(x_next_buf, x_buf, out=U[:, col])
        torch.sub(x_next2_buf, x_next_buf, out=V[:, col])

        n_cols = min(it, Q_hist)
        U_sub = U[:, :n_cols]
        V_sub = V[:, :n_cols]

        torch.sub(U_sub, V_sub, out=UV_diff[:, :n_cols])
        LHS = U_sub.T @ UV_diff[:, :n_cols]

        torch.sub(x_buf, x_next_buf, out=x_qn)
        RHS = U_sub.T @ x_qn

        try:
            alpha = torch.linalg.solve(LHS, RHS)
        except RuntimeError:
            alpha = torch.linalg.lstsq(LHS, RHS).solution

        # x_qn = x_next_buf - V_sub @ alpha
        torch.matmul(V_sub, alpha, out=x_qn)
        torch.sub(x_next_buf, x_qn, out=x_qn)

        _unflatten_PQ_gpu(x_qn, P_qn, Q_qn, M, K)

        _mapPQ_gpu(P_qn, Q_qn)
        _snap_q_gpu(Q_qn, y, K)

        # --- Conditional QN Acceptance ---
        ll_qn = logl_calc(G, P_qn, Q_qn, M, N, chunk_size, threads_per_block)

        if ll_qn > ll_prev_iter:
            P.copy_(P_qn)
            Q.copy_(Q_qn)
            ll_new = ll_qn
        else:
            P.copy_(P_next2)
            Q.copy_(Q_next2)
            ll_new = logl_calc(G, P_next2, Q_next2, M, N, chunk_size, threads_per_block)

        best_before = ll_best
        if ll_new > ll_best:
            ll_best = ll_new
            P_best.copy_(P)
            Q_best.copy_(Q)
        if best_before != -float("inf") and ll_new <= best_before + tol:
            wait += 1
        else:
            wait = 0

        log.info(
            f"    Iteration {it}, "
            f"Log-likelihood: {ll_new:.1f}, "
            f"Time: {time.time() - it_start:.3f}s"
        )

        diff = ll_new - ll_prev_iter
        if abs(diff) < tol:
            log.info(f"    Converged at iteration {it}.")
            break
        if wait >= patience:
            log.info(f"    Converged at iteration {it} after {wait} iterations without improvement.")
            break

        ll_prev_iter = ll_new

    log.info(f"\n    Final log-likelihood (supervised): {ll_best:.1f}")
    return P_best, Q_best
