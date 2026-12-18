import logging
import sys
import time
from typing import TYPE_CHECKING

import numpy as np

from . import utils
from .utils_c import batch_bvls_bpp, batch_bvls_bpp_per_sample, batch_cholesky_solve, tools

if TYPE_CHECKING:
    import torch

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


# ── Orientation helpers ───────────────────────────────────────────────────────
#
# A genotype count is only defined relative to an allele: G counts either A1 or
# A2, and the reader flips the whole matrix when its mean dosage is >= 0.5. A P
# matrix is the frequency of one specific allele, so projecting G against P is
# only meaningful when G and P count the same allele. The model is invariant
# under the joint complement (G -> 2 - G, P -> 1 - P), so the orientation is
# decided by fit: whichever of P or 1 - P explains G better.

def _projection_residual(Q: np.ndarray, B: np.ndarray, A: np.ndarray) -> float:
    """
    Description:
    Sum over samples of ||g_n / 2 - P q_n||^2 up to a term that is the same for
    both orientations (sum_j g_jn^2 / 4), so values are comparable across
    orientations for the same genotypes.

    Args:
        Q (np.ndarray): Ancestry estimates (N x K), rows on the simplex.
        B (np.ndarray): 0.5 * G^T P for the orientation being scored (N x K).
        A (np.ndarray): P^T P for the orientation being scored (K x K).

    Returns:
        float: Residual proxy (lower is a better fit).
    """
    return float(np.sum(-2.0 * np.sum(B * Q, axis=1) + np.sum((Q @ A) * Q, axis=1)))


def _solve_simplex_cpu(A: np.ndarray, B: np.ndarray, N: int, K: int) -> np.ndarray:
    """
    Description:
    Exact BVLS solve of A q = B on [0, 1] per sample, then normalisation onto the simplex.

    Args:
        A (np.ndarray): Covariance matrix (K x K).
        B (np.ndarray): Right-hand sides (N x K).
        N (int): Number of samples.
        K (int): Number of populations.

    Returns:
        np.ndarray: Simplex-projected Q (N x K).
    """
    Q_out = np.empty((N, K), dtype=np.float64)
    batch_bvls_bpp(A, B, Q_out, 0.0, 1.0)
    tools.mapQ_d(Q_out, N, K)
    return Q_out


# ── Missing genotypes ─────────────────────────────────────────────────────────
#
# A missing genotype must not enter the fit: sample n is fitted only on the SNPs
# it has, so its covariance is A_n = sum_{j observed in n} p_j p_j^T rather than
# the shared P^T P. A_n is built as P^T P minus the sum over the SNPs n lacks.

# Samples per block of per-sample covariances: at most _MISSING_BLOCK_MAX, and few
# enough that one block of K x K matrices fits in _MISSING_BLOCK_BYTES (two are kept).
_MISSING_BLOCK_MAX = 4096
_MISSING_BLOCK_BYTES = 32 << 20


def _missing_block_size(K: int) -> int:
    return min(_MISSING_BLOCK_MAX, max(64, _MISSING_BLOCK_BYTES // (8 * K * K)))


def _solve_simplex_per_sample(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Exact BVLS solve of A[n] q = B[n] on [0, 1] per sample, then normalisation onto the simplex."""
    nb, K = B.shape
    # Unconstrained warm start A[n]^-1 B[n]: Cholesky, pseudo-inverse where A[n] is singular
    X0 = np.empty((nb, K), dtype=np.float64)
    failed = np.zeros(nb, dtype=np.uint8)
    batch_cholesky_solve(A, B, X0, failed)
    if failed.any():
        f = failed.astype(bool)
        X0[f] = np.einsum("nij,nj->ni", np.linalg.pinv(A[f], hermitian=True), B[f])
    Q_out = np.empty((nb, K), dtype=np.float64)
    batch_bvls_bpp_per_sample(A, B, X0, Q_out, 0.0, 1.0)
    tools.mapQ_d(Q_out, nb, K)
    return Q_out


def _projection_residual_per_sample(Q: np.ndarray, B: np.ndarray, A: np.ndarray) -> float:
    """_projection_residual with one covariance matrix per sample (A is N x K x K)."""
    return float(np.sum(-2.0 * np.sum(B * Q, axis=1) + np.einsum("ni,nij,nj->n", Q, A, Q)))


def _project_skipping_missing(
    G: "np.ndarray | torch.Tensor",
    P: np.ndarray,
    B: np.ndarray,
    s: np.ndarray,
    M: int,
    N: int,
    K: int,
    align_orientation: bool,
) -> np.ndarray:
    """
    Description:
    Solves the projection with missing genotypes left out of each sample's fit.
    B and s must already exclude the missing entries (they contribute 0).
    A sample with fewer observed genotypes than K is undetermined and gets Q = 1/K.

    Args:
        G (np.ndarray | torch.Tensor): 2-bit packed genotypes (ceil(M / 4) x N, uint8). A tensor,
            possibly on a GPU, is copied to host memory one block of samples at a time.
        P (np.ndarray): Allele frequencies (M x K).
        B (np.ndarray): 0.5 * G^T P over observed entries (N x K).
        s (np.ndarray): Per-sample dosage sums over observed entries (N).
        M (int): Number of SNPs.
        N (int): Number of samples.
        K (int): Number of populations.
        align_orientation (bool): Also fit against 1 - P and keep the better fit.

    Returns:
        np.ndarray: Q (N x K).
    """
    P = np.ascontiguousarray(P, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    A_full = P.T @ P
    P_comp = 1.0 - P
    A_comp_full = P_comp.T @ P_comp

    Q_given = np.empty((N, K), dtype=np.float64)
    Q_comp = np.empty((N, K), dtype=np.float64) if align_orientation else None
    rss_given = rss_comp = 0.0
    too_few = np.zeros(N, dtype=bool)
    min_observed = min(K, M)
    block = max(1, min(_missing_block_size(K), N))
    # Two reused buffers of per-sample K x K matrices: A_miss, which becomes A_n in place, and A_comp_n
    A_buf = np.empty((block, K, K), dtype=np.float64)
    A_comp_buf = np.empty((block, K, K), dtype=np.float64) if align_orientation else None
    u_buf = np.empty((block, K), dtype=np.float64)
    c_buf = np.empty(block, dtype=np.float64)
    for n0 in range(0, N, block):
        n1 = min(n0 + block, N)
        nb = n1 - n0
        A_miss, u_miss, c_miss = A_buf[:nb], u_buf[:nb], c_buf[:nb]
        if hasattr(G, "cpu"):
            G_blk = utils.ensure_packed(np.ascontiguousarray(G[:, n0:n1].cpu().numpy()), M)
            tools.projection_missing_stats(G_blk, P, M, 0, nb, A_miss, u_miss, c_miss)
        else:
            tools.projection_missing_stats(G, P, M, n0, n1, A_miss, u_miss, c_miss)
        too_few[n0:n1] = M - c_miss < min_observed

        if align_orientation:
            # sum over missing SNPs of (1 - p)(1 - p)^T = c 11^T - u 1^T - 1 u^T + sum p p^T
            A_comp_n = A_comp_buf[:nb]
            np.subtract(c_miss[:, None, None], u_miss[:, :, None], out=A_comp_n)
            A_comp_n -= u_miss[:, None, :]
            A_comp_n += A_miss
            np.subtract(A_comp_full[None, :, :], A_comp_n, out=A_comp_n)

        A_n = A_miss
        np.subtract(A_full[None, :, :], A_miss, out=A_n)
        Q_given[n0:n1] = _solve_simplex_per_sample(A_n, B[n0:n1])
        rss_given += _projection_residual_per_sample(Q_given[n0:n1], B[n0:n1], A_n)

        if align_orientation:
            B_comp = np.ascontiguousarray(0.5 * s[n0:n1, None] - B[n0:n1])
            Q_comp[n0:n1] = _solve_simplex_per_sample(A_comp_n, B_comp)
            rss_comp += _projection_residual_per_sample(Q_comp[n0:n1], B_comp, A_comp_n)

    Q_out = Q_given
    if align_orientation and rss_comp < rss_given:
        log.info("    P orientation: genotype encoding matches 1 - P; projecting against 1 - P.")
        Q_out = Q_comp
    if too_few.any():
        log.warning(f"    {int(too_few.sum())} sample(s) have fewer than {min_observed} observed genotypes; "
                    "their Q is set to 1/K.")
        Q_out[too_few] = 1.0 / K
    return Q_out


# ── CPU (NumPy / Cython) Chunked ALS Projection ───────────────────────────────

def optimize_projection_cpu(
    G: np.ndarray,
    P: np.ndarray,
    chunk_size: int,
    Q: np.ndarray | None = None,
    K: int | None = None,
    M: int | None = None,
    N: int | None = None,
    align_orientation: bool = True,
) -> np.ndarray:
    """
    Description:
    Projects target samples onto pre-trained allele frequencies P using
    chunked Alternating Least Squares (ALS) with exact bounded variable
    least squares (BVLS) via Block Principal Pivoting on CPU.

    Evaluates the target covariance in a single memory-efficient streaming pass
    over genotype chunks (uint8), followed by a closed-form BVLS solve.

    Args:
        G (np.ndarray): Genotype matrix (M x N, uint8).
        P (np.ndarray): Fixed allele-frequency matrix (M x K).
        chunk_size (int): SNP batch size for streaming accumulation (required).
        Q (np.ndarray | None): Optional initial ancestry matrix (N x K). Updated in-place if provided.
        K (int | None): Number of ancestral populations (inferred if None).
        M (int | None): Number of SNPs (inferred if None).
        N (int | None): Number of individuals (inferred if None).
        align_orientation (bool): If True, also fit against 1 - P and keep the
            orientation with the better fit. The orientation of G is set by the
            reader and need not match the allele that P describes. Set False to
            use P exactly as given.

    Returns:
        np.ndarray: Optimised ancestry-proportion matrix Q (N x K).
    """
    t0 = time.time()

    M_snps, N_samples = G.shape
    if M is None:
        M = P.shape[0]
    if N is None:
        N = N_samples
    if K is None:
        K = P.shape[1]

    G = utils.ensure_packed(G, M)
    # 1. Covariance matrix A = P^T P (K x K)
    A_cov_P = np.ascontiguousarray(P.T @ P, dtype=np.float64)

    # 2. Accumulate target B = 0.5 * G^T P and per-sample dosage sums s = G^T 1
    #    in streaming chunks of SNPs.
    B = np.zeros((N, K), dtype=np.float64)
    s = np.zeros(N, dtype=np.float64)
    actual_chunk = min(chunk_size, M)
    chunk_buf = np.empty((actual_chunk, N), dtype=np.float32)
    any_missing = False

    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)
        n_chunk = end - start
        g_slice = tools.unpack_block(G, start, end)
        buf = chunk_buf[:n_chunk]
        np.copyto(buf, g_slice)

        # Missing genotypes (value 3) contribute nothing to B and s
        missing = (g_slice == 3)
        if np.any(missing):
            buf[missing] = 0.0
            any_missing = True

        B += 0.5 * (buf.T @ P[start:end])
        s += buf.sum(axis=0, dtype=np.float64)

    B = np.ascontiguousarray(B, dtype=np.float64)

    if any_missing:
        # 3'. Missing genotypes: fit each sample on its observed SNPs only
        Q_out = _project_skipping_missing(G, P, B, s, M, N, K, align_orientation)
    else:
        # 3. Exact BVLS solve on simplex, for P as given
        Q_out = _solve_simplex_cpu(A_cov_P, B, N, K)

    # 4. The genotype encoding is only defined up to a global complement (see
    #    _projection_residual). Also fit against 1 - P, using 0.5 G^T (1 - P) =
    #    0.5 s - B, and keep whichever orientation explains G better.
    if align_orientation and not any_missing:
        P_comp = 1.0 - P
        A_comp = np.ascontiguousarray(P_comp.T @ P_comp, dtype=np.float64)
        B_comp = np.ascontiguousarray(0.5 * s[:, None] - B, dtype=np.float64)
        Q_comp = _solve_simplex_cpu(A_comp, B_comp, N, K)
        rss_given = _projection_residual(Q_out, B, A_cov_P)
        rss_comp = _projection_residual(Q_comp, B_comp, A_comp)
        if rss_comp < rss_given:
            log.info("    P orientation: genotype encoding matches 1 - P; projecting against 1 - P.")
            Q_out = Q_comp

    if Q is not None:
        np.copyto(Q, Q_out)
        return Q

    log.info(f"    Projection finished in {time.time() - t0:.3f}s.")
    return Q_out


# ── GPU / MPS Chunked ALS Projection ──────────────────────────────────────────

def optimize_projection_gpu(
    G: "torch.Tensor",
    P: "torch.Tensor",
    chunk_size: int,
    Q: "torch.Tensor | None" = None,
    K: int | None = None,
    M: int | None = None,
    N: int | None = None,
    device: "torch.device | None" = None,
    threads_per_block: int | None = None,
    align_orientation: bool = True,
) -> "torch.Tensor":
    """
    Description:
    Projects target samples onto pre-trained allele frequencies P using
    chunked Alternating Least Squares (ALS) with exact bounded variable
    least squares (BVLS) on GPU / MPS.

    Accumulates the target covariance via cuBLAS/MPS Tensor Cores in a single
    streaming pass over packed 2-bit genotype chunks, followed by a parallel
    BVLS solve.

    Args:
        G (torch.Tensor): Genotype tensor (packed 2-bit format on CPU or device).
        P (torch.Tensor): Fixed allele-frequency tensor (M x K).
        chunk_size (int): SNP batch size for streaming accumulation (required).
        Q (torch.Tensor | None): Optional initial ancestry tensor (N x K). Updated in-place if provided.
        K (int | None): Number of ancestral populations (inferred if None).
        M (int | None): Number of SNPs (inferred if None).
        N (int | None): Number of individuals (inferred if None).
        device (torch.device | None): Computation device (CUDA or MPS).
        threads_per_block (int | None): Threads per block for kernels.
        align_orientation (bool): If True, also fit against 1 - P and keep the better fit.
            See optimize_projection_cpu.

    Returns:
        torch.Tensor: Optimised ancestry-proportion tensor Q on the target device.
    """
    import torch

    t0 = time.time()

    if device is None:
        device = P.device
    if threads_per_block is None:
        threads_per_block = utils.get_tuning_params(device)

    dtype = utils.get_dtype(device)
    if M is None:
        M = P.shape[0]
    if K is None:
        K = P.shape[1]
    if N is None:
        N = Q.shape[0] if Q is not None else G.shape[1]

    P_work = P.to(dtype=torch.float32, device=device)

    def _solve(A_t: "torch.Tensor", B_t: "torch.Tensor") -> "torch.Tensor":
        """BVLS solve of A q = B on [0, 1], then clamp and row-normalise onto the simplex."""
        B_solve = B_t.to(dtype=dtype).contiguous()
        if device.type == "mps":
            from .utils_c import metal
            Q_t = metal.batch_bvls_bpp_mps(A_t, B_solve, 0.0, 1.0)
        else:
            Q_t = torch.ops.bvls_kernel.batch_bvls_bpp_cuda(A_t, B_solve, 0.0, 1.0)
        Q_t.clamp_(min=1e-5, max=1.0 - 1e-5)
        Q_t.div_(Q_t.sum(dim=1, keepdim=True))
        return Q_t

    # 1. Covariance matrix A = P^T P (K x K)
    A_cov_P = torch.matmul(P_work.t(), P_work).to(dtype=dtype).contiguous()

    # 2. Accumulate target B = 0.5 * G^T P and per-sample dosage sums s = G^T 1
    #    in streaming chunks of SNPs
    B = torch.zeros((N, K), dtype=torch.float32, device=device)
    s = torch.zeros((N,), dtype=torch.float32, device=device)
    unpacker = utils.get_unpacker(device, threads_per_block)
    any_missing = False

    n_batches = int(np.ceil(M / chunk_size))
    for w in range(n_batches):
        start = w * chunk_size
        end = min(start + chunk_size, M)
        n_active = end - start

        g_unpacked = unpacker(G, start, n_active, M)
        buf = g_unpacked.to(dtype=torch.float32)

        # Missing genotypes (value 3) contribute nothing to B and s
        missing = (g_unpacked == 3)
        if missing.any():
            buf[missing] = 0.0
            any_missing = True

        B += 0.5 * torch.matmul(buf.t(), P_work[start:end])
        s += buf.sum(dim=0)

    if any_missing:
        # 3'. Missing genotypes: fit each sample on its observed SNPs only. The
        #     per-sample covariances are solved on CPU (the device BVLS kernels
        #     take one shared covariance matrix).
        log.info("    Missing genotypes found: solving each sample on its observed SNPs (on CPU).")
        Q_np = _project_skipping_missing(
            G, P.detach().cpu().double().numpy(), B.cpu().double().numpy(),
            s.cpu().double().numpy(), M, N, K, align_orientation)
        Q_out = torch.from_numpy(Q_np).to(device=device, dtype=dtype)
    else:
        # 3. Exact BVLS solve on target device, for P as given
        Q_out = _solve(A_cov_P, B)

    # 4. Orientation: also fit against 1 - P (see _projection_residual) and keep the better fit
    if align_orientation and not any_missing:
        P_comp = 1.0 - P_work
        A_comp = torch.matmul(P_comp.t(), P_comp).to(dtype=dtype).contiguous()
        B_comp = 0.5 * s[:, None] - B
        Q_comp = _solve(A_comp, B_comp)
        rss_given = _projection_residual(
            Q_out.cpu().double().numpy(), B.cpu().double().numpy(), A_cov_P.cpu().double().numpy())
        rss_comp = _projection_residual(
            Q_comp.cpu().double().numpy(), B_comp.cpu().double().numpy(), A_comp.cpu().double().numpy())
        if rss_comp < rss_given:
            log.info("    P orientation: genotype encoding matches 1 - P; projecting against 1 - P.")
            Q_out = Q_comp

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

    if Q is not None:
        Q.copy_(Q_out)
        return Q

    log.info(f"    Projection finished in {time.time() - t0:.3f}s.")
    return Q_out


# Aliases for backward compatibility
optimize_projection = optimize_projection_cpu
optimize_projection_als = optimize_projection_cpu
optimize_projection_als_gpu = optimize_projection_gpu
