"""
SQP block relaxation with adaptive slow-mode jumps ("sqpjump") on CPU (algorithm: slow_jump.py).
"""
import logging
import sys
import time

import numpy as np

from ..src.utils import ensure_packed
from ..src.utils_c.cython import sqp, tools
from .br_qn import q_hessian_block_size
from .slow_jump import DEFAULT_DEPTH, TOL_SCALE, jump_coefficients

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


def optimize_jump(G: np.ndarray, P: np.ndarray, Q: np.ndarray, max_iter: int,
                  K: int, M: int, N: int, tol: float, patience: int,
                  depth: int = DEFAULT_DEPTH, verbose: bool = True,
                  q_block: int | None = None, kappa: float = 1.0, grow: float = 1.25,
                  shrink: float = 0.5, kappa_max: float = 1.0, kappa_min: float = 0.05,
                  rho_max: float = 0.995, scale_tol: bool = True,
                  trace: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Description:
    Optimizes P and Q on CPU with SQP block sweeps accelerated by adaptive slow-mode jumps.

    Args:
        G (np.ndarray): Genotype matrix (packed or M x N uint8).
        P (np.ndarray): Initial P (M x K); overwritten with the result.
        Q (np.ndarray): Initial Q (N x K); overwritten with the result.
        max_iter (int): Maximum iterations (two sweeps each).
        K, M, N (int): Problem dimensions.
        tol (float): BR-QN convergence tolerance; scaled by TOL_SCALE unless scale_tol is False.
        patience (int): Iterations without beating the best log-likelihood by tol before stopping.
        depth (int): Secant pairs kept for the jump (1 = slowest mode only).
        verbose (bool): Log iteration progress.
        q_block (int | None): Q-Hessian tile size; derived from K if None.
        kappa, grow, shrink, kappa_max, kappa_min (float): Adaptive jump-size multiplier.
        rho_max (float): Largest per-mode contraction rate used in the jump.
        scale_tol (bool): Apply TOL_SCALE to tol.
        trace (list | None): If given, (time, log-likelihood) is appended every iteration.

    Returns:
        tuple[np.ndarray, np.ndarray]: Optimized (P, Q) (the input arrays, updated in place).
    """
    G = ensure_packed(G, M)
    if scale_tol:
        tol = tol * TOL_SCALE
    _, _, vt = np.linalg.svd(np.ones((1, K)), full_matrices=True)
    v_kk = np.ascontiguousarray(vt.T, dtype=np.float64)
    if q_block is None:
        q_block = q_hessian_block_size(K)

    dim = (M + N) * K
    try:
        # x, x1, x2, y, best as (M + N) x K blocks; P and Q are row views.
        bufs = [np.empty((M + N, K), dtype=np.float64) for _ in range(5)]
        W = np.zeros((2 * depth, dim), dtype=np.float64)  # rows: U block, then V block
    except MemoryError as exc:
        req_mb = (5 + 2 * depth) * dim * 8 / (1024 ** 2)
        raise MemoryError(
            f"Out of memory allocating sqpjump buffers (~{req_mb:.1f} MiB for M={M}, N={N}, K={K})."
        ) from exc
    x, x1, x2, y, best = bufs
    x[:M] = P
    x[M:] = Q

    def sweep(src, dst):
        sqp.update_q_sqp(G, src[M:], dst[M:], src[:M], None, None, v_kk, M, N, K, q_block)
        sqp.update_p_sqp(G, dst[M:], src[:M], dst[:M], M, N, K)

    def ll(z):
        return tools.loglikelihood_packed(G.ctypes.data, M, N, z[:M], z[M:])

    ll_x = ll(x)
    ll_prev = ll_x
    ll_best = ll_x
    best[:] = x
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
        xf, x1f, x2f, yf = x.ravel(), x1.ravel(), x2.ravel(), y.ravel()
        np.subtract(x1f, xf, out=W[col])
        np.subtract(x2f, x1f, out=W[depth + col])
        UtW = W[:n_hist] @ W.T
        t = jump_coefficients(UtW, n_hist, depth, col, rho_max)
        if n_hist == 1:
            np.multiply(W[depth + col], kappa * t[0], out=yf)
        else:
            np.dot(t * kappa, W[depth:depth + n_hist], out=yf)
        yf += x2f
        sqp.project_p_box(y[:M], M, K)
        sqp.project_q_simplex(y[M:], N, K)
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
            best[:] = x
        if ll_new <= best_before + tol:
            wait += 1
        else:
            wait = 0

        if verbose:
            log.info(
                f"    Iteration {it}, "
                f"Log-likelihood: {ll_new:.1f}, "
                f"Time: {time.time() - it_start:.3f}s"
            )
        if abs(ll_new - ll_prev) < tol:
            if verbose:
                log.info(f"    Converged at iteration {it}.")
            break
        if wait >= patience:
            if verbose:
                log.info(f"    Converged at iteration {it} after {wait} iterations without improvement.")
            break
        ll_prev = ll_new

    if verbose:
        log.info(f"\n    Final log-likelihood: {ll_best:.1f} ({n_acc}/{it} jumps accepted)")
    P[:] = best[:M]
    Q[:] = best[M:]
    return P, Q
