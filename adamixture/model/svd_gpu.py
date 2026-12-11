import logging
import math
import time

import torch

from ..src import utils

log = logging.getLogger(__name__)

def eigSVD_gpu(C: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Description:
    GPU-accelerated Singular Value Decomposition (SVD) via eigendecomposition
    of the covariance matrix (C @ C^T).

    Args:
        C (torch.Tensor): Input matrix of shape (L, N) or (L, M).

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: (U, S, V) matrices from SVD.
    """
    device = C.device
    orig_dtype = C.dtype
    C_work = C.to(torch.float64) if device.type != 'mps' else C
    cov = C_work @ C_work.transpose(-2, -1)

    # Use native MPS eigh if supported (PyTorch >= 2.14); fallback to CPU otherwise
    if device.type == 'mps' and not utils.supports_mps_linalg():
        D, V = torch.linalg.eigh(cov.cpu())
        D, V = D.to(device), V.to(device)
    else:
        D, V = torch.linalg.eigh(cov)

    S = torch.sqrt(torch.clamp(D, min=0.0))
    U = (C_work.transpose(-2, -1) @ V) / torch.clamp(S, min=1e-12)

    idx = torch.arange(V.shape[1]-1, -1, -1, device=device)
    U, S, V = U[:, idx], S.flip(0), V[:, idx]
    return U.to(orig_dtype), S.to(orig_dtype), V.to(orig_dtype)

def _SVD_gpu_once(G: torch.Tensor, N: int, M: int, f: torch.Tensor, k: int, seed: int,
                  power: int, tol: float, chunk_size: int, device: torch.device,
                  threads_per_block: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Description:
    Randomized SVD with Dynamic Shifts optimized for GPU. Processes 2-bit
    packed genotypes in chunks to manage VRAM usage.

    Args:
        G (torch.Tensor): Packed 2-bit genotype matrix (uint8).
        N (int): Number of individuals.
        M (int): Number of SNPs.
        f (torch.Tensor): 1D tensor of allele frequencies.
        k (int): Target rank (number of components).
        seed (int): Random seed for the projection basis.
        power (int): Number of power iterations.
        tol (float): Relative error tolerance for convergence.
        chunk_size (int): Number of individuals per batch.
        device (torch.device): GPU computation device.
        threads_per_block (int, optional): CUDA thread block size. Defaults to 256.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: (U matrix, S vector, V matrix).
    """
    t0 = time.time()
    k_prime = max(k + 10, 20)
    L = k_prime

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    proj_basis = torch.randn((M, L), dtype=torch.float32, generator=gen, device=device)

    if _use_fused_svd(G, M, L, device):
        return _SVD_gpu_fused(G, N, M, f, k, power, tol, chunk_size, device, proj_basis, t0)

    accum_mat = torch.zeros((N, L), dtype=torch.float32, device=device)

    n_batches = math.ceil(M / chunk_size)
    unpacker = utils.get_centering_unpacker(device, threads_per_block)

    # Patterson-Price genetic PCA weighting for ancestral individual subspace V
    f_work = f.to(device=device, dtype=torch.float32)
    w_patterson = 1.0 / torch.sqrt(2.0 * torch.clamp(f_work * (1.0 - f_work), min=1e-4))

    # 1) Prime iteration
    log.info("    1) Prime iteration...")
    ts = time.time()
    for w in range(n_batches):
        start_idx = w * chunk_size
        end_idx = min(start_idx + chunk_size, M)
        actual_chunk_size = end_idx - start_idx
        X = unpacker(G, f, start_idx, actual_chunk_size, M)
        X = X * w_patterson[start_idx:end_idx].unsqueeze(1)

        accum_mat.addmm_(X.T, proj_basis[start_idx:end_idx])

    orth_matrix, _, _ = eigSVD_gpu(accum_mat.T)
    accum_mat.zero_()
    log.info(f"        time={time.time() - ts:.4f}s")

    # 2) Power iterations
    log.info("    2) Power iterations...")
    ts_power = time.time()
    alpha = torch.tensor(0.0, device=device)
    singular_vals = torch.zeros(L, device=device)

    for i in range(power):
        for w in range(n_batches):
            start_idx = w * chunk_size
            end_idx = min(start_idx + chunk_size, M)
            actual_chunk_size = end_idx - start_idx

            X = unpacker(G, f, start_idx, actual_chunk_size, M)
            X = X * w_patterson[start_idx:end_idx].unsqueeze(1)

            proj_basis[start_idx:end_idx] = X @ orth_matrix
            accum_mat.addmm_(X.T, proj_basis[start_idx:end_idx])

        Q, S, _ = eigSVD_gpu(accum_mat.sub(orth_matrix, alpha=alpha.item()).T)
        accum_mat.zero_()

        if i > 0:
            s_current = S + alpha
            rel_diff = torch.abs(s_current - singular_vals) / torch.maximum(s_current, torch.tensor(1e-12, device=device))
            max_err = torch.max(rel_diff[:k])
            if max_err < tol:
                log.info(f"        Converged at iteration {i}.")
                break
            singular_vals.copy_(s_current)
        else:
            singular_vals.copy_(S + alpha)

        if S[-1] > alpha:
            alpha = 0.5 * (S[-1] + alpha)

        orth_matrix.copy_(Q)

    log.info(f"        time={time.time() - ts_power:.4f}s")

    # 3) Build projection
    log.info("    3) Build small matrix...")
    ts_build = time.time()
    for w in range(n_batches):
        start_idx = w * chunk_size
        end_idx = min(start_idx + chunk_size, M)
        actual_chunk_size = end_idx - start_idx
        X = unpacker(G, f, start_idx, actual_chunk_size, M)
        proj_basis[start_idx:end_idx] = X @ orth_matrix
    log.info(f"        time={time.time() - ts_build:.4f}s")

    # 4) SVD of condensed matrix
    log.info("    4) SVD of small matrix...")
    ts_svd = time.time()
    u_cond, s_all, v_cond = eigSVD_gpu(proj_basis.T)
    log.info(f"        time={time.time() - ts_svd:.4f}s")

    S_final = s_all[:k].contiguous()
    U_final = u_cond[:, :k].contiguous()
    V_final = (orth_matrix @ v_cond[:, :k]).contiguous()

    total_time = time.time() - t0
    log.info(f"\n    Total time for SVD={total_time:.3f}s")

    return U_final, S_final, V_final


def _use_fused_svd(G: torch.Tensor, M: int, L: int, device: torch.device) -> bool:
    """Fused packed-genotype SVD passes apply (CUDA, packed G, supported rank)."""
    if device.type != "cuda" or not utils.is_packed_genotype_tensor(G, M):
        return False
    from . import fused_gpu
    return utils.fused_enabled(G, 1) and fused_gpu.svd_rank_bucket(L) is not None


def _SVD_gpu_fused(G: torch.Tensor, N: int, M: int, f: torch.Tensor, k: int, power: int,
                   tol: float, chunk_size: int, device: torch.device,
                   proj_basis: torch.Tensor, t0: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Same randomized SVD with dynamic shifts as ``_SVD_gpu_once``, but each pass over
    the centred genotypes (X @ V and X^T @ U) is a single fused kernel on the 2-bit
    packed matrix instead of unpacking float32 chunks and calling matmul.
    """
    from . import fused_gpu
    L = proj_basis.size(1)
    f_work = f.to(device=device, dtype=torch.float32)
    w_patterson = 1.0 / torch.sqrt(2.0 * torch.clamp(f_work * (1.0 - f_work), min=1e-4))

    log.info("    1) Prime iteration...")
    ts = time.time()
    accum_mat = fused_gpu.svd_xtu(G, f_work, w_patterson, proj_basis, M, N, chunk_size)
    orth_matrix, _, _ = eigSVD_gpu(accum_mat.T)
    log.info(f"        time={time.time() - ts:.4f}s")

    log.info("    2) Power iterations...")
    ts_power = time.time()
    alpha = torch.tensor(0.0, device=device)
    singular_vals = torch.zeros(L, device=device)
    for i in range(power):
        proj_basis = fused_gpu.svd_xv(G, f_work, w_patterson, orth_matrix, M, chunk_size)
        accum_mat = fused_gpu.svd_xtu(G, f_work, w_patterson, proj_basis, M, N, chunk_size)

        Q, S, _ = eigSVD_gpu(accum_mat.sub(orth_matrix, alpha=alpha.item()).T)

        if i > 0:
            s_current = S + alpha
            rel_diff = torch.abs(s_current - singular_vals) / torch.maximum(s_current, torch.tensor(1e-12, device=device))
            max_err = torch.max(rel_diff[:k])
            if max_err < tol:
                log.info(f"        Converged at iteration {i}.")
                break
            singular_vals.copy_(s_current)
        else:
            singular_vals.copy_(S + alpha)

        if S[-1] > alpha:
            alpha = 0.5 * (S[-1] + alpha)

        orth_matrix = Q.contiguous()
    log.info(f"        time={time.time() - ts_power:.4f}s")

    log.info("    3) Build small matrix...")
    ts_build = time.time()
    proj_basis = fused_gpu.svd_xv(G, f_work, None, orth_matrix, M, chunk_size)
    log.info(f"        time={time.time() - ts_build:.4f}s")

    log.info("    4) SVD of small matrix...")
    ts_svd = time.time()
    u_cond, s_all, v_cond = eigSVD_gpu(proj_basis.T)
    log.info(f"        time={time.time() - ts_svd:.4f}s")

    S_final = s_all[:k].contiguous()
    U_final = u_cond[:, :k].contiguous()
    V_final = (orth_matrix @ v_cond[:, :k]).contiguous()
    log.info(f"\n    Total time for SVD={time.time() - t0:.3f}s")
    return U_final, S_final, V_final


def SVD_gpu(G: torch.Tensor, N: int, M: int, f: torch.Tensor, k: int, seed: int,
            power: int, tol: float, chunk_size: int, device: torch.device,
            threads_per_block: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run randomized SVD on GPU, retrying the full SVD with smaller chunks on CUDA OOM.
    """
    current_chunk_size = chunk_size

    while True:
        try:
            if current_chunk_size != chunk_size:
                log.warning(f"    Retrying SVD with chunk_size={current_chunk_size}.")
            return _SVD_gpu_once(
                G, N, M, f, k, seed, power, tol, current_chunk_size,
                device, threads_per_block
            )
        except RuntimeError as exc:
            if not utils.is_gpu_oom(exc) or current_chunk_size <= utils.MIN_GPU_CHUNK_SIZE:
                raise
            current_chunk_size = utils.reduce_gpu_chunk_or_raise(
                current_chunk_size, exc, "running SVD"
            )
