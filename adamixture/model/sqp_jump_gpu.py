"""
SQP block relaxation with adaptive slow-mode jumps ("sqpjump") on GPU (algorithm: slow_jump.py).
"""
import logging
import sys
import time

import torch

from ..src import utils
from .br_qn_gpu import _mapPQ_gpu, compute_grad_hess_P_gpu, compute_grad_hess_Q_gpu
from .slow_jump import DEFAULT_DEPTH, TOL_SCALE, jump_coefficients

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


def _optimize_jump_gpu_once(G: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, max_iter: int,
                            K: int, M: int, N: int, tol: float, depth: int, patience: int,
                            device: torch.device, chunk_size: int, threads_per_block: int,
                            kappa: float = 1.0, grow: float = 1.25, shrink: float = 0.5,
                            kappa_max: float = 1.0, kappa_min: float = 0.05,
                            rho_max: float = 0.995,
                            trace: list | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Description:
    Optimizes P and Q with SQP block sweeps accelerated by adaptive slow-mode jumps.

    Args:
        G (torch.Tensor): Packed genotype matrix (M_bytes x N, uint8) on GPU.
        P (torch.Tensor): Initial P matrix (M x K) on GPU.
        Q (torch.Tensor): Initial Q matrix (N x K) on GPU.
        max_iter (int): Maximum iterations (two sweeps each).
        K (int): Number of ancestral populations.
        M (int): Number of SNPs.
        N (int): Number of individuals.
        tol (float): Log-likelihood change below which the run stops.
        depth (int): Number of secant pairs kept for the jump.
        patience (int): Iterations without beating the best log-likelihood by tol before stopping.
        device (torch.device): Computation device.
        chunk_size (int): SNP chunk size.
        threads_per_block (int): Threads per block for GPU kernels.
        kappa, grow, shrink, kappa_max, kappa_min (float): Adaptive jump-size multiplier.
        rho_max (float): Largest per-mode contraction rate used in the jump.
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
    x, x1, x2, y, best = bufs

    def views(z):
        return z[:mk].view(M, K), z[mk:].view(N, K)

    xP, xQ = views(x)
    xP.copy_(P)
    xQ.copy_(Q)
    W = torch.zeros((dim, 2 * depth), dtype=dtype, device=device)  # [U | V] ring buffer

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
    ll_prev = ll_x
    ll_best = ll_x
    best.copy_(x)
    wait = 0
    n_hist = 0
    col = -1
    n_acc = 0
    it = 0

    for it in range(1, max_iter + 1):
        it_start = time.time()
        sweep(x, x1)
        sweep(x1, x2)

        col = (col + 1) % depth
        n_hist = min(n_hist + 1, depth)
        torch.sub(x1, x, out=W[:, col])
        torch.sub(x2, x1, out=W[:, depth + col])
        UtW = (W[:, :n_hist].T @ W).cpu().numpy()
        t = jump_coefficients(UtW, n_hist, depth, col, rho_max)
        t_dev = torch.from_numpy(t).to(device=device, dtype=dtype)
        torch.add(x2, W[:, depth:depth + n_hist] @ t_dev, alpha=kappa, out=y)
        _mapPQ_gpu(*views(y))
        ll_y = ll(y)

        if ll_y > ll_x + tol:
            # clear gain: keep the jump (one log-likelihood this iteration)
            x, y = y, x
            ll_new = ll_y
            kappa = min(kappa * grow, kappa_max)
            n_acc += 1
        else:
            # marginal or failed jump: compare with the plain double sweep
            ll_2 = ll(x2)
            if ll_y > ll_2:
                x, y = y, x
                ll_new = ll_y
                n_acc += 1
            else:
                x, x2 = x2, x
                ll_new = ll_2
            kappa = max(kappa * shrink, kappa_min)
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
        if abs(ll_new - ll_prev) < tol:
            log.info(f"    Converged at iteration {it}.")
            break
        if wait >= patience:
            log.info(f"    Converged at iteration {it} after {wait} iterations without improvement.")
            break
        ll_prev = ll_new

    log.info(f"\n    Final log-likelihood: {ll_best:.1f} ({n_acc}/{it} jumps accepted)")
    bP, bQ = views(best)
    return bP.clone(), bQ.clone()


def optimize_jump_gpu(G: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, max_iter: int,
                      K: int, M: int, N: int, tol: float, patience: int,
                      device: torch.device, chunk_size: int, threads_per_block: int,
                      depth: int = DEFAULT_DEPTH) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Description:
    Run the SQP + slow-mode-jump GPU optimizer, retrying with smaller chunks on GPU OOM.

    Args:
        G, P, Q, max_iter, K, M, N, patience, device, chunk_size, threads_per_block: as in
            br_qn_gpu.optimize_original_gpu.
        tol (float): BR-QN convergence tolerance; sqpjump uses tol * TOL_SCALE.
        depth (int): Secant pairs kept for the jump (1 = slowest mode only).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Optimized (P, Q).
    """
    current_chunk_size = chunk_size
    while True:
        try:
            if current_chunk_size != chunk_size:
                log.warning(f"    Retrying SQP + slow-mode jumps with chunk_size={current_chunk_size}.")
            return _optimize_jump_gpu_once(G, P, Q, max_iter, K, M, N, tol * TOL_SCALE, depth, patience,
                                           device, current_chunk_size, threads_per_block)
        except RuntimeError as exc:
            if not utils.is_gpu_oom(exc) or current_chunk_size <= utils.MIN_GPU_CHUNK_SIZE:
                raise
            current_chunk_size = utils.reduce_gpu_chunk_or_raise(
                current_chunk_size, exc, "running SQP + slow-mode jumps"
            )
