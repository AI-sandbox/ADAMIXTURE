import logging
import sys
import time

import numpy as np

from ..src import utils
from ..src.utils_c import tools

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

def eigSVD(X: np.ndarray, k: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Description:
    Computes the Singular Value Decomposition (SVD) of a matrix X using
    eigen-decomposition of its covariance (X^T @ X).

    Args:
        X (np.ndarray): Input matrix of shape (m, n).
        k (int | None): Optional number of singular components to retain.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (U, S, V) matrices from SVD.
    """
    X64 = X.astype(np.float64, copy=False)
    D, V = np.linalg.eigh(X64.T @ X64)
    if k is not None:
        D = D[::-1][:k]
        V = np.ascontiguousarray(V[:, ::-1][:, :k])
    else:
        D = D[::-1]
        V = np.ascontiguousarray(V[:, ::-1])

    S = np.sqrt(np.maximum(D, 0.0))
    U = X64 @ (V * (1.0 / np.maximum(S, 1e-12)))
    out_dtype = X.dtype
    return U.astype(out_dtype, copy=False), S.astype(out_dtype, copy=False), V.astype(out_dtype, copy=False)

def RSVD(G: np.ndarray, N: int, M: int, f: np.ndarray, k: int, seed: int,
         power: int, tol: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Description:
    Randomized Singular Value Decomposition with Dynamic Shifts (dashSVD)
    using tiled packed-genotype passes (no float chunk materialisation).

    Args:
        G (np.ndarray): Input genotype matrix (unpacked or packed).
        N (int): Number of individuals (rows).
        M (int): Number of SNPs (columns).
        f (np.ndarray): Allele frequencies buffer.
        k (int): Target rank (number of components).
        seed (int): Random seed for the projection basis.
        power (int): Number of power iterations for subspace refinement.
        tol (float): Relative error tolerance for convergence.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (U matrix, S vector, V matrix).
    """
    t0 = time.time()
    G = utils.ensure_packed(G, M)
    rng = np.random.default_rng(seed)

    # Execution parameters
    alpha = np.float32(0.0)
    k_prime = max(k + 10, 20)

    # Internal buffers
    accum_mat = np.zeros((N, k_prime), dtype=np.float32)
    proj_basis = rng.standard_normal(size=(M, k_prime), dtype=np.float32)

    # Patterson-Price genetic PCA weighting for ancestral individual subspace V
    w_patterson = np.ascontiguousarray(
        1.0 / np.sqrt(2.0 * np.maximum(f * (1.0 - f), 1e-4)),
        dtype=np.float32,
    )

    # 1) Prime iteration
    log.info("    1) Prime iteration...")
    t_prime = time.time()
    f = np.ascontiguousarray(f, dtype=np.float32)
    tools.svd_xtp(G, M, N, f, w_patterson, proj_basis, accum_mat)

    orth_matrix, _, _ = eigSVD(accum_mat)
    accum_mat.fill(0.0)
    log.info(f"        time={time.time() - t_prime:.4f}s")

    # 2) Power iterations
    log.info("    2) Power iterations...")
    t_power = time.time()
    singular_vals = np.zeros(k_prime, dtype=np.float32)
    for i in range(power):
        orth_matrix = np.ascontiguousarray(orth_matrix, dtype=np.float32)
        if not tools.svd_xtx_o(G, M, N, f, w_patterson, orth_matrix, accum_mat):
            # Fallback when per-thread H buffer exceeds 256 MB: reuse proj_basis for X @ orth.
            tools.svd_xo(G, M, N, f, w_patterson, orth_matrix, proj_basis)
            tools.svd_xtp(G, M, N, f, w_patterson, proj_basis, accum_mat)

        accum_mat -= alpha * orth_matrix
        orth_matrix, s_vals, _ = eigSVD(accum_mat)
        accum_mat.fill(0.0)

        if i > 0:
            s_current = s_vals + alpha
            rel_diff = np.abs(s_current - singular_vals[:len(s_current)]) / np.maximum(s_current, 1e-12)
            max_err = np.max(rel_diff[:k])
            if max_err < tol:
                log.info(f"        Converged at iteration {i}.")
                break
            singular_vals[:len(s_current)] = s_current
        else:
            singular_vals[:len(s_vals)] = s_vals + alpha

        # Dynamic shift update
        if s_vals[-1] > alpha:
            alpha = np.float32(0.5 * (s_vals[-1] + alpha))

    log.info(f"        time={time.time() - t_power:.4f}s")

    # 3) Build projection
    log.info("    3) Build small matrix...")
    t_build = time.time()
    orth_matrix = np.ascontiguousarray(orth_matrix, dtype=np.float32)
    tools.svd_xo(G, M, N, f, None, orth_matrix, proj_basis)
    del w_patterson, accum_mat
    log.info(f"        time={time.time() - t_build:.4f}s")

    # 4) SVD of condensed matrix
    log.info("    4) SVD of small matrix...")
    t_svd = time.time()
    U, S, v_cond = eigSVD(proj_basis, k=k)
    del proj_basis
    log.info(f"        time={time.time() - t_svd:.4f}s")

    # Rotate right singular vectors
    V = np.matmul(orth_matrix, v_cond)

    total_time = time.time() - t0
    log.info(f"\n    Total time for SVD={total_time:.3f}s")

    return U, S, V
