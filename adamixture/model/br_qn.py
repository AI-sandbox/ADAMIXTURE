import logging
import sys
import time

import numpy as np

from ..src.utils import ensure_packed

from ..src.utils_c.cython import sqp, tools
from ..src.utils_c.cython.br_qn import qn_apply_ZAL, qn_extrapolate_ZAL, update_UV_ZAL

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


def _allocate_pq_work_buffers(
    P: np.ndarray,
    Q: np.ndarray,
    M: int,
    N: int,
    K: int,
):
    """Allocate the 4 working (M + N) x K double buffers with an actionable OOM error."""
    try:
        PQ = np.empty((M + N, K), dtype=np.float64)
        P_cur, Q_cur = PQ[:M], PQ[M:]
        P_cur[:] = P
        Q_cur[:] = Q
        x_buf = PQ.ravel()

        PQ_next = np.empty((M + N, K), dtype=np.float64)
        P_next, Q_next = PQ_next[:M], PQ_next[M:]
        x_next_buf = PQ_next.ravel()

        PQ_next2 = np.empty((M + N, K), dtype=np.float64)
        P_next2, Q_next2 = PQ_next2[:M], PQ_next2[M:]
        x_next2_buf = PQ_next2.ravel()

        PQ_qn = np.empty((M + N, K), dtype=np.float64)
        P_qn, Q_qn = PQ_qn[:M], PQ_qn[M:]
        x_qn = PQ_qn.ravel()
    except MemoryError as exc:
        req_mb = 4 * (M + N) * K * 8 / (1024 ** 2)
        raise MemoryError(
            f"Out of memory allocating BR-QN parameter buffers (~{req_mb:.1f} MiB required for M={M}, N={N}, K={K})."
        ) from exc

    return (
        PQ, P_cur, Q_cur, x_buf,
        PQ_next, P_next, Q_next, x_next_buf,
        PQ_next2, P_next2, Q_next2, x_next2_buf,
        PQ_qn, P_qn, Q_qn, x_qn,
    )


def allocate_zal_history_buffers(
    M: int,
    N: int,
    K: int,
    Q_hist: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Allocate float32 ZAL Quasi-Newton history buffers (U, V) without altering Q_hist."""
    dim = (M + N) * K
    q_hist_eff = max(1, int(Q_hist))
    try:
        U = np.zeros(dim * q_hist_eff, dtype=np.float32)
        V = np.zeros(dim * q_hist_eff, dtype=np.float32)
        UtUmV_workspace = np.zeros(q_hist_eff * (q_hist_eff + 1), dtype=np.float64)
        coeff_workspace = np.zeros(q_hist_eff, dtype=np.float64)
        return U, V, UtUmV_workspace, coeff_workspace, q_hist_eff
    except MemoryError as exc:
        req_mb = (2 * q_hist_eff * dim * 4 + q_hist_eff * (q_hist_eff + 2) * 8) / (1024 ** 2)
        raise MemoryError(
            f"Out of memory allocating BR-QN ZAL history buffers "
            f"(~{req_mb:.1f} MiB required for M={M}, N={N}, K={K}, Q_hist={q_hist_eff})."
        ) from exc


# Tail jumps: step-size adaptation (same defaults as the sqpjump solver) and the back-off cap on
# iterations skipped after consecutive rejected jumps.
JUMP_RHO_MAX = 0.995
JUMP_GROW = 1.25
JUMP_SHRINK = 0.5
JUMP_KAPPA_MAX = 1.0
JUMP_KAPPA_MIN = 0.05
JUMP_SKIP_MAX = 7


def q_hessian_block_size(K: int) -> int:
    """Individuals per Q-Hessian tile so the per-thread workspace,
    B * (K(K+1)/2 + 3K + 9) doubles, stays near 64 KB."""
    per_individual = K * (K + 1) // 2 + 3 * K + 9
    return min(256, max(16, (8192 // per_individual) // 8 * 8))

def polish_sqp_qn(G: np.ndarray, P_init: np.ndarray, Q_init: np.ndarray,
                  M: int, N: int, K: int,
                  n_iters: int = 3, Q_hist: int = 3,
                  q_block: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Polishes a cross-validation fold with the same SQP + ZAL quasi-Newton
    optimizer as the main BR-QN run. Early stopping is disabled so every fold
    receives exactly ``n_iters`` iterations from its global-fit warm start.
    """
    P = np.array(P_init, dtype=np.float64, copy=True)
    Q = np.array(Q_init, dtype=np.float64, copy=True)
    return optimize_original(
        G, P, Q,
        max_iter=n_iters,
        K=K,
        M=M,
        N=N,
        tol=0.0,
        Q_hist=Q_hist,
        patience=n_iters + 1,
        verbose=False,
        q_block=q_block,
    )


def optimize_original(G: np.ndarray, P: np.ndarray, Q: np.ndarray, max_iter: int,
                      K: int, M: int, N: int, tol: float, Q_hist: int,
                      patience: int, verbose: bool = True,
                      q_block: int | None = None,
                      jump_rtol: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Description:
    Optimizes the P and Q matrices using the original ADMIXTURE algorithm on CPU:
    Sequential Quadratic Programming (SQP) block updates with ZAL Quasi-Newton acceleration.

    Args:
        G (np.ndarray): Input genotype matrix (M x N, uint8).
        P (np.ndarray): Pre-initialized P matrix (M x K).
        Q (np.ndarray): Pre-initialized Q matrix (N x K).
        max_iter (int): Maximum SQP iterations.
        K (int): Number of ancestral populations.
        M (int): Number of SNPs.
        N (int): Number of individuals.
        tol (float): Relative convergence tolerance.
        Q_hist (int): Depth of ZAL Quasi-Newton acceleration history.
        patience (int): Iterations without log-likelihood improvement before stopping.
        verbose (bool): If True, log iteration progress and final likelihood.
        q_block (int | None): Q-Hessian tile size from the outer K run. If None, derived from K.
        jump_rtol (float): If > 0, once an iteration changes the log-likelihood by less than
            this fraction of it (the slow tail), later iterations also try a slow-mode jump
            along their latest secant and keep it only when it raises the log-likelihood.
            0 disables the tail jumps.

    Returns:
        tuple[np.ndarray, np.ndarray]: Optimized (P, Q) matrices.
    """
    G = ensure_packed(G, M)
    # 1. Precompute Vt matrix from SVD of ones(1, K)
    _, _, vt = np.linalg.svd(np.ones((1, K)), full_matrices=True)
    v_kk = np.ascontiguousarray(vt.T, dtype=np.float64)
    if q_block is None:
        q_block = q_hessian_block_size(K)

    # 2. Allocate buffers cleanly (lazy best snapshot + clean OOM reporting)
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

    # 3. Initialize log-likelihood tracking
    ll_prev_iter = -float("inf")
    ll_best = -float("inf")
    best_in_cur = False
    wait = 0

    # Slow-mode tail jumps (as in sqp_jump.py): enabled once an iteration gains less than
    # jump_rtol * |LL|; kappa adapts like sqpjump's jump multiplier. The jump buffer is
    # allocated on first use.
    in_tail = False
    kappa = 1.0
    skip = streak = 0
    PQ_jump = P_jump = Q_jump = x_jump = None

    for it in range(1, max_iter + 1):
        it_start = time.time()

        # --- SQP Update 1: (P_cur, Q_cur) -> (P_next, Q_next) ---
        sqp.update_q_sqp(G, Q_cur, Q_next, P_cur, None, None, v_kk, M, N, K, q_block)
        sqp.update_p_sqp(G, Q_next, P_cur, P_next, M, N, K)

        # --- SQP Update 2: (P_next, Q_next) -> (P_next2, Q_next2) ---
        sqp.update_q_sqp(G, Q_next, Q_next2, P_next, None, None, v_kk, M, N, K, q_block)
        sqp.update_p_sqp(G, Q_next2, P_next, P_next2, M, N, K)

        # --- ZAL QN acceleration (pre-projection damped retries toward x_next2) ---
        update_UV_ZAL(U, V, x_buf, x_next_buf, x_next2_buf, it, Q_hist, dim)

        n_cols = min(it, Q_hist)
        ll_base = tools.loglikelihood_packed(G.ctypes.data, M, N, P_next2, Q_next2)
        ok_qn = qn_extrapolate_ZAL(
            x_qn, x_next_buf, x_buf, U, V, n_cols, dim, UtUmV_workspace, coeff_workspace
        )
        accept_qn = False
        if ok_qn:
            for attempt, scale in enumerate((1.0, 0.5, 0.25)):
                if attempt > 0:
                    qn_apply_ZAL(x_qn, x_next_buf, x_next2_buf, V, n_cols, dim, coeff_workspace, scale)
                sqp.project_p_box(P_qn, M, K)
                sqp.project_q_simplex(Q_qn, N, K)
                ll_qn = tools.loglikelihood_packed(G.ctypes.data, M, N, P_qn, Q_qn)
                if ll_qn > ll_base:
                    accept_qn = True
                    break
        ll_new = ll_qn if accept_qn else ll_base

        accept_jump = False
        if in_tail and skip > 0:
            skip -= 1
        elif in_tail:
            # Extra candidate in the slow tail: extrapolate the double sweep along its slowest
            # mode, y = x2 + kappa * rho_c / (1 - rho_c) * v with rho = <u, v> / <u, u> from this
            # iteration's secant pair; keep it only if it beats the chosen point.
            if PQ_jump is None:
                PQ_jump = np.empty_like(PQ)
                P_jump, Q_jump = PQ_jump[:M], PQ_jump[M:]
                x_jump = PQ_jump.ravel()
            off = ((it - 1) % Q_hist) * dim
            u = U[off:off + dim].astype(np.float64)
            uu = float(u @ u)
            if uu > 0.0:
                v = V[off:off + dim].astype(np.float64)
                rho = float(u @ v) / uu
                rho_c = min(max(rho, -JUMP_RHO_MAX), JUMP_RHO_MAX)
                np.multiply(v, kappa * rho_c / (1.0 - rho_c), out=v)
                np.add(x_next2_buf, v, out=x_jump)
                sqp.project_p_box(P_jump, M, K)
                sqp.project_q_simplex(Q_jump, N, K)
                ll_y = tools.loglikelihood_packed(G.ctypes.data, M, N, P_jump, Q_jump)
                if ll_y > ll_new:
                    accept_jump = True
                    ll_new = ll_y
                    kappa = min(kappa * JUMP_GROW, JUMP_KAPPA_MAX)
                    streak = 0
                else:
                    kappa = max(kappa * JUMP_SHRINK, JUMP_KAPPA_MIN)
                    # Back off after consecutive misses (skip 1, 3, 7, ... iterations).
                    streak += 1
                    skip = min((1 << streak) - 1, JUMP_SKIP_MAX)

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

        if accept_jump:
            PQ, PQ_jump = PQ_jump, PQ
            P_cur, P_jump = P_jump, P_cur
            Q_cur, Q_jump = Q_jump, Q_cur
            x_buf, x_jump = x_jump, x_buf
        elif accept_qn:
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

        if verbose:
            log.info(
                f"    Iteration {it}, "
                f"Log-likelihood: {ll_new:.1f}, "
                f"Time: {time.time() - it_start:.3f}s"
            )

        diff = ll_new - ll_prev_iter
        if abs(diff) < tol:
            if verbose:
                log.info(f"    Converged at iteration {it}.")
            break
        if wait >= patience:
            if verbose:
                log.info(f"    Converged at iteration {it} after {wait} iterations without improvement.")
            break
        if jump_rtol > 0.0 and not in_tail and abs(diff) < jump_rtol * abs(ll_new):
            in_tail = True

        ll_prev_iter = ll_new

    if best_in_cur or P_best is None:
        P_best, Q_best = P_cur, Q_cur

    if verbose:
        log.info(f"\n    Final log-likelihood: {ll_best:.1f}")
    P[:] = P_best
    Q[:] = Q_best
    return P_best, Q_best
