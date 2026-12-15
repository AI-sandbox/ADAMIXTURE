"""
SQP block relaxation with adaptive momentum ("sqpmom") on CPU (algorithm: sqp_momentum.py).
"""
import logging
import sys
import time

import numpy as np

from ..src.utils import ensure_packed
from ..src.utils_c.cython import sqp, tools
from .br_qn import q_hessian_block_size
from .sqp_momentum import BETA_MAX, STOP_STREAK, TOL_SCALE, next_beta

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


def optimize_mom(G: np.ndarray, P: np.ndarray, Q: np.ndarray, max_iter: int,
                 K: int, M: int, N: int, tol: float, patience: int,
                 verbose: bool = True, q_block: int | None = None,
                 beta_max: float = BETA_MAX, stop_streak: int = STOP_STREAK,
                 trace: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Description:
    Optimizes P and Q on CPU with single SQP block sweeps from an adaptive momentum look-ahead.

    Args:
        G (np.ndarray): Genotype matrix (packed or M x N uint8).
        P (np.ndarray): Initial P (M x K); overwritten with the result.
        Q (np.ndarray): Initial Q (N x K); overwritten with the result.
        max_iter (int): Maximum iterations (one sweep each, two on a restart).
        K, M, N (int): Problem dimensions.
        tol (float): brqn tolerance; an iteration counts as converged when |dLL| < tol * TOL_SCALE.
        patience (int): Iterations without beating the best log-likelihood by that tolerance.
        verbose (bool): Log iteration progress.
        q_block (int | None): Q-Hessian tile size; derived from K if None.
        beta_max (float): Upper clip of the momentum coefficient.
        stop_streak (int): Consecutive iterations with |dLL| < tol required to stop.
        trace (list | None): If given, (time, log-likelihood) is appended every iteration.

    Returns:
        tuple[np.ndarray, np.ndarray]: Optimized (P, Q) (the input arrays, updated in place).
    """
    G = ensure_packed(G, M)
    tol = tol * TOL_SCALE
    _, _, vt = np.linalg.svd(np.ones((1, K)), full_matrices=True)
    v_kk = np.ascontiguousarray(vt.T, dtype=np.float64)
    if q_block is None:
        q_block = q_hessian_block_size(K)

    try:
        # x, x_prev, y, x1, best, d_prev as (M + N) x K blocks; P and Q are row views.
        bufs = [np.empty((M + N, K), dtype=np.float64) for _ in range(6)]
    except MemoryError as exc:
        req_mb = 6 * (M + N) * K * 8 / (1024 ** 2)
        raise MemoryError(
            f"Out of memory allocating sqpmom buffers (~{req_mb:.1f} MiB for M={M}, N={N}, K={K})."
        ) from exc
    x, x_prev, y, x1, best, d_prev = bufs
    x[:M] = P
    x[M:] = Q

    def sweep(src, dst):
        sqp.update_q_sqp(G, src[M:], dst[M:], src[:M], None, None, v_kk, M, N, K, q_block)
        sqp.update_p_sqp(G, dst[M:], src[:M], dst[:M], M, N, K)

    def ll(z):
        return tools.loglikelihood_packed(G.ctypes.data, M, N, z[:M], z[M:])

    ll_x = ll(x)
    ll_best = ll_x
    best[:] = x
    beta = 0.0
    have_prev = False
    wait = 0
    streak = 0
    n_restart = 0
    it = 0

    for it in range(1, max_iter + 1):
        it_start = time.time()
        if beta > 0.0:
            np.subtract(x, x_prev, out=y)
            y *= beta
            y += x
            sqp.project_p_box(y[:M], M, K)
            sqp.project_q_simplex(y[M:], N, K)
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

        np.subtract(x1, x, out=y)  # y = d_t
        if have_prev:
            yf, df = y.ravel(), d_prev.ravel()
            # einsum, not BLAS: spinning BLAS threads would slow the OpenMP passes that follow
            beta = next_beta(float(np.einsum("i,i->", yf, df)), float(np.einsum("i,i->", df, df)), beta_max)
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
        streak = streak + 1 if abs(diff) < tol else 0
        if streak >= stop_streak:
            if verbose:
                log.info(f"    Converged at iteration {it}.")
            break
        if wait >= patience:
            if verbose:
                log.info(f"    Converged at iteration {it} after {wait} iterations without improvement.")
            break

    if verbose:
        log.info(f"\n    Final log-likelihood: {ll_best:.1f} ({n_restart}/{it} momentum restarts)")
    P[:] = best[:M]
    Q[:] = best[M:]
    return P, Q
