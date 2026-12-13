import logging
import sys
import time

import numpy as np
import torch

from ..src import utils
from . import fused_gpu

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

def _flatten_PQ_gpu_inplace(P: torch.Tensor, Q: torch.Tensor, out: torch.Tensor) -> None:
    """
    Description:
    Flattens P and Q in-place into a pre-allocated 1-D parameter vector.

    Args:
        P (torch.Tensor): P tensor (M x K).
        Q (torch.Tensor): Q tensor (N x K).
        out (torch.Tensor): Pre-allocated flat output tensor.

    Returns:
        None
    """
    mk = P.numel()
    out[:mk].copy_(P.ravel())
    out[mk:].copy_(Q.ravel())

def _unflatten_PQ_gpu(x: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, M: int, K: int) -> None:
    """
    Description:
    Unflattens a 1-D parameter vector back into pre-allocated P and Q matrices.

    Args:
        x (torch.Tensor): Flattened parameter vector of length M*K + N*K.
        P (torch.Tensor): Pre-allocated output P matrix (M x K) on GPU.
        Q (torch.Tensor): Pre-allocated output Q matrix (N x K) on GPU.
        M (int): Number of SNPs.
        K (int): Number of ancestral populations.

    Returns:
        None
    """
    P.copy_(x[:M * K].view(M, K))
    Q.copy_(x[M * K:].view(-1, K))

def _mapPQ_gpu(P: torch.Tensor, Q: torch.Tensor) -> None:
    """
    Description:
    Projects P and Q back onto the feasible set (non-negative, Q rows sum to 1).

    Args:
        P (torch.Tensor): P matrix (M x K) on GPU.
        Q (torch.Tensor): Q matrix (N x K) on GPU.

    Returns:
        None
    """
    torch.clamp_(P, 1e-5, 1.0 - 1e-5)
    torch.clamp_(Q, 1e-5, 1.0 - 1e-5)
    Q.div_(Q.sum(dim=1, keepdim=True))

def _use_fused(G: torch.Tensor, P: torch.Tensor, M: int) -> bool:
    """True when the fused packed CUDA kernels apply (CUDA float64 P, packed G)."""
    return (P.device.type == "cuda" and P.dtype == torch.float64
            and utils.is_packed_genotype_tensor(G, M)
            and utils.fused_enabled(G, P.size(1)))


# Row-slice length for the float64 ZAL Gram / step products: each slice holds about three
# (rows x n_cols) float64 temporaries, kept near ZAL_SLICE_BYTES whatever dim is.
ZAL_SLICE_BYTES = 48 << 20


# Tail jumps: step-size adaptation (same defaults as the sqpjump solver) and the back-off cap on
# iterations skipped after consecutive rejected jumps.
JUMP_RHO_MAX = 0.995
JUMP_GROW = 1.25
JUMP_SHRINK = 0.5
JUMP_KAPPA_MAX = 1.0
JUMP_KAPPA_MIN = 0.05
JUMP_SKIP_MAX = 7


def _zal_slice_rows(n_cols: int) -> int:
    return max(4096, ZAL_SLICE_BYTES // (3 * 8 * max(1, n_cols)))


# Compilation
_mapPQ_compiled = utils.lazy_compile(_mapPQ_gpu)


def _grad_hess_q_chunk(
    G_chunk: torch.Tensor,
    P_chunk: torch.Tensor,
    Q: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Description:
    Computes Q-side gradient and Hessian contributions for one genotype chunk. The
    per-individual Hessians are one matrix product of the stacked weights against the
    flattened outer products p p^T and (1-p)(1-p)^T of every SNP.

    Args:
        G_chunk (torch.Tensor): Unpacked genotype chunk (chunk_size x N).
        P_chunk (torch.Tensor): P rows matching the genotype chunk (chunk_size x K).
        Q (torch.Tensor): Current Q tensor (N x K).
        dtype (torch.dtype): Floating-point dtype for calculations.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Gradient (N x K) and Hessian (N x K x K) contributions.
    """
    C, K = P_chunk.shape
    qp = torch.matmul(P_chunk, Q.T)
    qp = torch.clamp(qp, min=1e-10, max=1.0 - 1e-10)

    mask = (G_chunk != 3).to(dtype)
    g = G_chunk.to(dtype) * mask
    inv_a = 1.0 / qp
    inv_b = 1.0 / (1.0 - qp)
    coeff_a = g * inv_a
    coeff_b = (2.0 * mask - g) * inv_b
    one_minus_p = 1.0 - P_chunk

    Xtz = torch.matmul(coeff_a.T, P_chunk) + torch.matmul(coeff_b.T, one_minus_p)

    outer = torch.cat([
        (P_chunk[:, :, None] * P_chunk[:, None, :]).reshape(C, K * K),
        (one_minus_p[:, :, None] * one_minus_p[:, None, :]).reshape(C, K * K),
    ], 0)
    H_coeff = torch.cat([coeff_a * inv_a, coeff_b * inv_b], 0)
    XtX = torch.matmul(H_coeff.T, outer).view(-1, K, K)
    return Xtz, XtX


def _grad_hess_p_chunk(
    G_chunk: torch.Tensor,
    P_chunk: torch.Tensor,
    Q: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Description:
    Computes P-side gradient and Hessian contributions for one genotype chunk.

    Args:
        G_chunk (torch.Tensor): Unpacked genotype chunk (chunk_size x N).
        P_chunk (torch.Tensor): P rows matching the genotype chunk (chunk_size x K).
        Q (torch.Tensor): Current Q tensor (N x K).
        dtype (torch.dtype): Floating-point dtype for calculations.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Gradient and Hessian components.
    """
    qp = torch.matmul(P_chunk, Q.T)
    qp = torch.clamp(qp, min=1e-10, max=1.0 - 1e-10)

    mask = (G_chunk != 3).to(dtype)
    g = G_chunk.to(dtype)

    coeff_a = (g / qp) * mask
    coeff_b = ((2.0 - g) / (1.0 - qp)) * mask
    Xtz = torch.matmul(coeff_a - coeff_b, Q)

    # Contracting the individuals of every SNP as a single (C x N) @ (N x K*K)
    # product loses about 20x float32 accuracy on MPS, which moves the optimum.
    H_coeff = (g / (qp * qp) + (2.0 - g) / ((1.0 - qp) * (1.0 - qp))) * mask
    XtX = torch.einsum('ji,ik,il->jkl', H_coeff, Q, Q)
    return Xtz, XtX


_grad_hess_q_chunk_compiled = utils.lazy_compile(_grad_hess_q_chunk)
_grad_hess_p_chunk_compiled = utils.lazy_compile(_grad_hess_p_chunk)


def compute_grad_hess_Q_gpu(G: torch.Tensor, Q: torch.Tensor, P: torch.Tensor,
                            XtX_q: torch.Tensor, Xtz_q: torch.Tensor,
                            M: int, chunk_size: int,
                            unpacker, dtype: torch.dtype) -> None:
    """
    Description:
    Computes the gradient and Hessian of the log-likelihood with respect to Q on GPU.

    Args:
        G (torch.Tensor): Packed genotype matrix (M_bytes x N, uint8).
        Q (torch.Tensor): Current Q matrix (N x K).
        P (torch.Tensor): Current P matrix (M x K).
        XtX_q (torch.Tensor): Pre-allocated buffer for Hessian (N x K x K).
        Xtz_q (torch.Tensor): Pre-allocated buffer for Gradient (N x K).
        M (int): Number of SNPs.
        chunk_size (int): Size of chunks to process at once.
        unpacker (function): Unpacker function for packed genotype bytes.
        dtype (torch.dtype): Target computation data type.

    Returns:
        None
    """
    if _use_fused(G, P, M):
        fused_gpu.q_grad_hess(G, P, Q, M, XtX_q, Xtz_q, chunk_size)
        return
    XtX_q.zero_()
    Xtz_q.zero_()
    for i in range(0, M, chunk_size):
        end = min(i + chunk_size, M)
        actual_chunk_size = end - i
        G_chunk = unpacker(G, i, actual_chunk_size, M) # (C, N)
        P_chunk = P[i:end] # (C, K)
        Xtz_chunk, XtX_chunk = _grad_hess_q_chunk_compiled(G_chunk, P_chunk, Q, dtype)

        Xtz_q.add_(Xtz_chunk)
        XtX_q.add_(XtX_chunk)


def compute_grad_hess_P_gpu(G: torch.Tensor, Q: torch.Tensor, P: torch.Tensor,
                            XtX_p: torch.Tensor, Xtz_p: torch.Tensor,
                            M: int, chunk_size: int,
                            unpacker, dtype: torch.dtype) -> None:
    """
    Description:
    Computes the gradient and Hessian of the log-likelihood with respect to P on GPU.

    Args:
        G (torch.Tensor): Packed genotype matrix (M_bytes x N, uint8).
        Q (torch.Tensor): Current Q matrix (N x K).
        P (torch.Tensor): Current P matrix (M x K).
        XtX_p (torch.Tensor): Pre-allocated buffer for Hessian (M x K x K).
        Xtz_p (torch.Tensor): Pre-allocated buffer for Gradient (M x K).
        M (int): Number of SNPs.
        chunk_size (int): Size of chunks to process at once.
        unpacker (function): Unpacker function for packed genotype bytes.
        dtype (torch.dtype): Target computation data type.

    Returns:
        None
    """
    if _use_fused(G, P, M):
        fused_gpu.p_grad_hess(G, P, Q, M, XtX_p, Xtz_p, chunk_size)
        return
    XtX_p.zero_()
    Xtz_p.zero_()
    for i in range(0, M, chunk_size):
        end = min(i + chunk_size, M)
        actual_chunk_size = end - i
        G_chunk = unpacker(G, i, actual_chunk_size, M) # (C, N)
        P_chunk = P[i:end]
        Xtz_chunk, XtX_chunk = _grad_hess_p_chunk_compiled(G_chunk, P_chunk, Q, dtype)

        Xtz_p[i:end] = Xtz_chunk
        XtX_p[i:end] = XtX_chunk


def _optimize_original_gpu_once(G: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, max_iter: int,
                                K: int, M: int, N: int, tol: float, Q_hist: int,
                                patience: int, device: torch.device, chunk_size: int,
                                threads_per_block: int,
                                jump_rtol: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Description:
    Optimizes the P and Q matrices using the original ADMIXTURE algorithm on GPU:
    Sequential Quadratic Programming (SQP) block updates with ZAL Quasi-Newton acceleration.

    Args:
        G (torch.Tensor): Packed genotype matrix (M_bytes x N, uint8) on GPU.
        P (torch.Tensor): Pre-initialized P matrix (M x K) on GPU.
        Q (torch.Tensor): Pre-initialized Q matrix (N x K) on GPU.
        max_iter (int): Maximum SQP iterations.
        K (int): Number of ancestral populations.
        M (int): Number of SNPs.
        N (int): Number of individuals.
        tol (float): Relative convergence tolerance.
        Q_hist (int): Depth of ZAL Quasi-Newton acceleration history.
        patience (int): Iterations without log-likelihood improvement before stopping.
        device (torch.device): Computation device.
        chunk_size (int): Size of chunks to process at once.
        threads_per_block (int): Threads per block for GPU kernels.
        jump_rtol (float): If > 0, once an iteration changes the log-likelihood by less than
            this fraction of it (the slow tail), later iterations also try a slow-mode jump
            along their latest secant and keep it only when it raises the log-likelihood.
            0 disables the tail jumps.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Optimized (P, Q) tensors.
    """
    dtype = utils.get_dtype(device)

    # 1. Precompute Vt matrix from SVD of ones(1, K). Build it on CPU so the
    # MPS path never asks PyTorch for float64 or unsupported linalg kernels.
    ones_K = torch.ones((1, K), dtype=torch.float64)
    _, _, vt = torch.linalg.svd(ones_K, full_matrices=True)
    v_kk = vt.t().to(device=device, dtype=dtype).contiguous()

    # 2. Allocate buffers on GPU
    XtX_q = torch.zeros((N, K, K), dtype=dtype, device=device)
    Xtz_q = torch.zeros((N, K), dtype=dtype, device=device)
    XtX_p = torch.zeros((M, K, K), dtype=dtype, device=device)
    Xtz_p = torch.zeros((M, K), dtype=dtype, device=device)

    # QN history buffers in float32 (halves ZAL VRAM & bandwidth; no UV_diff needed)
    dim = M * K + N * K
    U = torch.zeros((dim, Q_hist), dtype=torch.float32, device=device)
    V = torch.zeros((dim, Q_hist), dtype=torch.float32, device=device)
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
        from ..src.utils_c import metal

        sqp_solve_q = metal.sqp_solve_q_mps
        sqp_solve_p = metal.sqp_solve_p_mps
    else:
        sqp_solve_q = torch.ops.sqp_kernel.sqp_solve_q_cuda
        sqp_solve_p = torch.ops.sqp_kernel.sqp_solve_p_cuda

    # --- Initialize log-likelihood ---
    ll_prev_iter = -float("inf")
    ll_best = -float("inf")
    wait = 0
    P_best = P.clone()
    Q_best = Q.clone()

    # Slow-mode tail jumps (as in sqp_jump_gpu.py): enabled once an iteration gains less than
    # jump_rtol * |LL|; kappa adapts like sqpjump's jump multiplier.
    in_tail = False
    kappa = 1.0
    skip = streak = n_tried = n_acc = 0

    for it in range(1, max_iter + 1):
        it_start = time.time()

        # --- SQP Update 1: (P, Q) -> (P_next, Q_next) ---
        compute_grad_hess_Q_gpu(G, Q, P, XtX_q, Xtz_q, M, chunk_size, unpacker, dtype)
        Xtz_q.neg_()
        Q_next = sqp_solve_q(XtX_q, Xtz_q, Q, v_kk, N, K)

        compute_grad_hess_P_gpu(G, Q_next, P, XtX_p, Xtz_p, M, chunk_size, unpacker, dtype)
        Xtz_p.neg_()
        P_next = sqp_solve_p(XtX_p, Xtz_p, P, M, K)

        # --- SQP Update 2: (P_next, Q_next) -> (P_next2, Q_next2) ---
        compute_grad_hess_Q_gpu(G, Q_next, P_next, XtX_q, Xtz_q, M, chunk_size, unpacker, dtype)
        Xtz_q.neg_()
        Q_next2 = sqp_solve_q(XtX_q, Xtz_q, Q_next, v_kk, N, K)

        compute_grad_hess_P_gpu(G, Q_next2, P_next, XtX_p, Xtz_p, M, chunk_size, unpacker, dtype)
        Xtz_p.neg_()
        P_next2 = sqp_solve_p(XtX_p, Xtz_p, P_next, M, K)

        # --- ZAL QN acceleration (FP32 secants, single-LL fast-path, pre-proj damping) ---
        _flatten_PQ_gpu_inplace(P, Q, x_buf)
        _flatten_PQ_gpu_inplace(P_next, Q_next, x_next_buf)
        _flatten_PQ_gpu_inplace(P_next2, Q_next2, x_next2_buf)

        # x_qn is free until the QN step: use it as scratch for the secant differences.
        col = (it - 1) % Q_hist
        torch.sub(x_next_buf, x_buf, out=x_qn)
        U[:, col].copy_(x_qn)
        torch.sub(x_next2_buf, x_next_buf, out=x_qn)
        V[:, col].copy_(x_qn)

        n_cols = min(it, Q_hist)
        U_sub = U[:, :n_cols]
        V_sub = V[:, :n_cols]

        # Tiny (n_cols x n_cols) Gram + RHS accumulated in float64 (float32 on MPS) to avoid
        # cancellation when U ~ V, over row slices so the float64 temporaries stay bounded.
        gram_dtype = torch.float64 if device.type != "mps" else torch.float32
        torch.sub(x_buf, x_next_buf, out=x_qn)
        LHS_t = torch.zeros((n_cols, n_cols), dtype=gram_dtype, device=device)
        RHS_t = torch.zeros(n_cols, dtype=gram_dtype, device=device)
        rows = _zal_slice_rows(n_cols)
        for s in range(0, dim, rows):
            e = min(s + rows, dim)
            U_c = U_sub[s:e].to(gram_dtype)
            LHS_t.addmm_(U_c.T, U_c - V_sub[s:e].to(gram_dtype))
            RHS_t.addmv_(U_c.T, x_qn[s:e].to(gram_dtype))
            del U_c
        LHS = LHS_t.cpu().numpy().astype(np.float64)
        RHS = RHS_t.cpu().numpy().astype(np.float64)

        trace = float(np.abs(np.diag(LHS)).sum())
        ridge = max(1e-12 * (trace / n_cols), 1e-300)
        LHS[np.diag_indices(n_cols)] += ridge
        ok_qn = True
        try:
            alpha_np = np.linalg.solve(LHS, RHS)
            if not np.all(np.isfinite(alpha_np)) or float(np.max(np.abs(alpha_np))) > 100.0:
                ok_qn = False
        except np.linalg.LinAlgError:
            ok_qn = False

        ll_base = logl_calc(G, P_next2, Q_next2, M, N, chunk_size, threads_per_block)
        accept_qn = False
        if ok_qn:
            alpha_d = torch.from_numpy(alpha_np).to(device=device, dtype=gram_dtype)
            # Damped pre-projection step toward x_next2: x_qn(scale) = x_next2 + scale * ((x_next - V @ alpha) - x_next2)
            for s in range(0, dim, rows):
                e = min(s + rows, dim)
                torch.sub(x_next_buf[s:e], (V_sub[s:e].to(gram_dtype) @ alpha_d).to(dtype), out=x_buf[s:e])
            x_buf.sub_(x_next2_buf)
            for scale in (1.0, 0.5, 0.25):
                torch.add(x_next2_buf, x_buf, alpha=scale, out=x_qn)
                _unflatten_PQ_gpu(x_qn, P_qn, Q_qn, M, K)
                _mapPQ_gpu(P_qn, Q_qn)
                ll_qn = logl_calc(G, P_qn, Q_qn, M, N, chunk_size, threads_per_block)
                if ll_qn > ll_base:
                    accept_qn = True
                    break

        if accept_qn:
            P.copy_(P_qn)
            Q.copy_(Q_qn)
            ll_new = ll_qn
        else:
            P.copy_(P_next2)
            Q.copy_(Q_next2)
            ll_new = ll_base

        if in_tail and skip > 0:
            skip -= 1
        elif in_tail:
            # Extra candidate in the slow tail: extrapolate the double sweep along its
            # slowest mode, y = x2 + kappa * rho_c / (1 - rho_c) * v with rho = <u, v> / <u, u>
            # from this iteration's secant pair; keep it only if it beats the chosen point.
            n_tried += 1
            # Dot products in gram_dtype: float64, or float32 on MPS (no float64 support).
            u_c, v_c = U[:, col].to(gram_dtype), V[:, col]
            uu = float(torch.dot(u_c, u_c))
            if uu > 0.0:
                rho = float(torch.dot(u_c, v_c.to(gram_dtype))) / uu
                rho_c = min(max(rho, -JUMP_RHO_MAX), JUMP_RHO_MAX)
                step = kappa * rho_c / (1.0 - rho_c)
                torch.add(x_next2_buf, v_c.to(dtype), alpha=step, out=x_qn)
                _unflatten_PQ_gpu(x_qn, P_qn, Q_qn, M, K)
                _mapPQ_gpu(P_qn, Q_qn)
                ll_y = logl_calc(G, P_qn, Q_qn, M, N, chunk_size, threads_per_block)
                if ll_y > ll_new:
                    P.copy_(P_qn)
                    Q.copy_(Q_qn)
                    ll_new = ll_y
                    kappa = min(kappa * JUMP_GROW, JUMP_KAPPA_MAX)
                    n_acc += 1
                    streak = 0
                else:
                    kappa = max(kappa * JUMP_SHRINK, JUMP_KAPPA_MIN)
                    # Back off after consecutive misses: skip 1, 3, 7, ... iterations
                    # (capped at JUMP_SKIP_MAX) so rejected jumps cost little LL work.
                    streak += 1
                    skip = min((1 << streak) - 1, JUMP_SKIP_MAX)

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
        if jump_rtol > 0.0 and not in_tail and abs(diff) < jump_rtol * abs(ll_new):
            in_tail = True

        ll_prev_iter = ll_new

    if n_tried:
        log.debug(f"    Tail jumps: {n_acc} accepted of {n_tried} tried.")
    log.info(f"\n    Final log-likelihood: {ll_best:.1f}")
    return P_best, Q_best


def optimize_original_gpu(G: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, max_iter: int,
                          K: int, M: int, N: int, tol: float, Q_hist: int,
                          patience: int, device: torch.device, chunk_size: int,
                          threads_per_block: int,
                          jump_rtol: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the BR-QN GPU optimizer, retrying the full optimizer with smaller chunks on CUDA OOM.
    `jump_rtol`: see _optimize_original_gpu_once.
    """
    current_chunk_size = chunk_size
    P_attempt = torch.empty_like(P)
    Q_attempt = torch.empty_like(Q)

    while True:
        P_attempt.copy_(P)
        Q_attempt.copy_(Q)
        try:
            if current_chunk_size != chunk_size:
                log.warning(f"    Retrying SQP + ZAL QN with chunk_size={current_chunk_size}.")
            return _optimize_original_gpu_once(
                G, P_attempt, Q_attempt, max_iter, K, M, N, tol, Q_hist, patience,
                device, current_chunk_size, threads_per_block, jump_rtol
            )
        except RuntimeError as exc:
            if not utils.is_gpu_oom(exc) or current_chunk_size <= utils.MIN_GPU_CHUNK_SIZE:
                raise
            current_chunk_size = utils.reduce_gpu_chunk_or_raise(
                current_chunk_size, exc, "running SQP + ZAL QN"
            )
