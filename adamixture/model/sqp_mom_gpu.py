"""
SQP block relaxation with adaptive momentum ("sqpmom") on GPU (algorithm: sqp_momentum.py).
"""
import logging
import sys
import time

import torch

from ..src import utils
from .br_qn_gpu import _mapPQ_gpu, compute_grad_hess_P_gpu, compute_grad_hess_Q_gpu
from .sqp_momentum import BETA_MAX, STOP_STREAK, TOL_SCALE, next_beta

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


def _optimize_mom_gpu_once(G: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, max_iter: int,
                           K: int, M: int, N: int, tol: float, patience: int,
                           device: torch.device, chunk_size: int, threads_per_block: int,
                           beta_max: float = BETA_MAX, stop_streak: int = STOP_STREAK,
                           trace: list | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Description:
    Optimizes P and Q with single SQP block sweeps from an adaptive momentum look-ahead.

    Args:
        G (torch.Tensor): Packed genotype matrix (M_bytes x N, uint8) on GPU.
        P (torch.Tensor): Initial P matrix (M x K) on GPU.
        Q (torch.Tensor): Initial Q matrix (N x K) on GPU.
        max_iter (int): Maximum iterations (one sweep each, two on a restart).
        K (int): Number of ancestral populations.
        M (int): Number of SNPs.
        N (int): Number of individuals.
        tol (float): Log-likelihood change below which an iteration counts as converged.
        patience (int): Iterations without beating the best log-likelihood by tol before stopping.
        device (torch.device): Computation device.
        chunk_size (int): SNP chunk size.
        threads_per_block (int): Threads per block for GPU kernels.
        beta_max (float): Upper clip of the momentum coefficient.
        stop_streak (int): Consecutive iterations with |dLL| < tol required to stop.
        trace (list | None): If given, (time, log-likelihood) is appended every iteration.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Optimized (P, Q).
    """
    dtype = utils.get_dtype(device)
    ones_K = torch.ones((1, K), dtype=torch.float64)
    _, _, vt = torch.linalg.svd(ones_K, full_matrices=True)
    v_kk = vt.t().to(device=device, dtype=dtype).contiguous()

    XtX_q = torch.zeros((N, K, K), dtype=dtype, device=device)
    Xtz_q = torch.zeros((N, K), dtype=dtype, device=device)
    XtX_p = torch.zeros((M, K, K), dtype=dtype, device=device)
    Xtz_p = torch.zeros((M, K), dtype=dtype, device=device)

    mk = M * K
    dim = mk + N * K
    # flat iterates; P and Q are views into them
    bufs = [torch.empty(dim, dtype=dtype, device=device) for _ in range(5)]
    x, x_prev, y, x1, best = bufs
    d_prev = torch.zeros(dim, dtype=dtype, device=device)

    def views(z):
        return z[:mk].view(M, K), z[mk:].view(N, K)

    xP, xQ = views(x)
    xP.copy_(P)
    xQ.copy_(Q)

    unpacker = utils.get_unpacker(device, threads_per_block)
    logl_calc = utils.get_logl_calculator(device)
    if device.type == "mps":
        from ..src.utils_c import metal
        sqp_solve_q = metal.sqp_solve_q_mps
        sqp_solve_p = metal.sqp_solve_p_mps
    else:
        sqp_solve_q = torch.ops.sqp_kernel.sqp_solve_q_cuda
        sqp_solve_p = torch.ops.sqp_kernel.sqp_solve_p_cuda

    def sweep(src, dst):
        sP, sQ = views(src)
        dP, dQ = views(dst)
        compute_grad_hess_Q_gpu(G, sQ, sP, XtX_q, Xtz_q, M, chunk_size, unpacker, dtype)
        Xtz_q.neg_()
        dQ.copy_(sqp_solve_q(XtX_q, Xtz_q, sQ, v_kk, N, K))
        compute_grad_hess_P_gpu(G, dQ, sP, XtX_p, Xtz_p, M, chunk_size, unpacker, dtype)
        Xtz_p.neg_()
        dP.copy_(sqp_solve_p(XtX_p, Xtz_p, sP, M, K))

    def ll(z):
        zP, zQ = views(z)
        return logl_calc(G, zP, zQ, M, N, chunk_size, threads_per_block)

    ll_x = ll(x)
    ll_best = ll_x
    best.copy_(x)
    beta = 0.0
    have_prev = False
    wait = 0
    streak = 0
    n_restart = 0
    it = 0

    for it in range(1, max_iter + 1):
        it_start = time.time()
        if beta > 0.0:
            torch.sub(x, x_prev, out=y)
            y.mul_(beta).add_(x)
            _mapPQ_gpu(*views(y))
            sweep(y, x1)
            ll_new = ll(x1)
            if ll_new <= ll_x:
                # the look-ahead sweep lost: plain sweep from x, restart the momentum
                sweep(x, x1)
                ll_new = ll(x1)
                n_restart += 1
        else:
            sweep(x, x1)
            ll_new = ll(x1)

        torch.sub(x1, x, out=y)  # y = d_t
        if have_prev:
            beta = next_beta(float(torch.dot(y, d_prev)), float(torch.dot(d_prev, d_prev)), beta_max)
        have_prev = True
        d_prev, y = y, d_prev
        x_prev, x, x1 = x, x1, x_prev
        diff = ll_new - ll_x
        ll_x = ll_new
        if trace is not None:
            trace.append((time.time(), ll_new))

        best_before = ll_best
        if ll_new > ll_best:
            ll_best = ll_new
            best.copy_(x)
        if ll_new <= best_before + tol:
            wait += 1
        else:
            wait = 0

        log.info(
            f"    Iteration {it}, "
            f"Log-likelihood: {ll_new:.1f}, "
            f"Time: {time.time() - it_start:.3f}s"
        )
        streak = streak + 1 if abs(diff) < tol else 0
        if streak >= stop_streak:
            log.info(f"    Converged at iteration {it}.")
            break
        if wait >= patience:
            log.info(f"    Converged at iteration {it} after {wait} iterations without improvement.")
            break

    log.info(f"\n    Final log-likelihood: {ll_best:.1f} ({n_restart}/{it} momentum restarts)")
    bP, bQ = views(best)
    return bP.clone(), bQ.clone()


def optimize_mom_gpu(G: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, max_iter: int,
                     K: int, M: int, N: int, tol: float, patience: int,
                     device: torch.device, chunk_size: int, threads_per_block: int,
                     beta_max: float = BETA_MAX,
                     stop_streak: int = STOP_STREAK) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Description:
    Run the SQP + adaptive-momentum GPU optimizer, retrying with smaller chunks on GPU OOM.

    Args:
        G, P, Q, max_iter, K, M, N, tol, patience, device, chunk_size, threads_per_block: as in
            br_qn_gpu.optimize_original_gpu.
            tol is the brqn tolerance; sqpmom stops at tol * TOL_SCALE.
        beta_max (float): Upper clip of the momentum coefficient.
        stop_streak (int): Consecutive iterations with |dLL| < tol required to stop.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Optimized (P, Q).
    """
    current_chunk_size = chunk_size
    while True:
        try:
            if current_chunk_size != chunk_size:
                log.warning(f"    Retrying SQP + momentum with chunk_size={current_chunk_size}.")
            return _optimize_mom_gpu_once(G, P, Q, max_iter, K, M, N, tol * TOL_SCALE, patience, device,
                                          current_chunk_size, threads_per_block, beta_max, stop_streak)
        except RuntimeError as exc:
            if not utils.is_gpu_oom(exc) or current_chunk_size <= utils.MIN_GPU_CHUNK_SIZE:
                raise
            current_chunk_size = utils.reduce_gpu_chunk_or_raise(
                current_chunk_size, exc, "running SQP + momentum"
            )
