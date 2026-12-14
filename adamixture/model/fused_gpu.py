"""
Thin Python wrappers around the fused packed-genotype CUDA kernels
(``adamixture/src/utils_c/cuda/fused_kernel.cu``).

The kernels read the 2-bit packed genotype matrix directly, so when G lives on
the GPU a whole sweep over all SNPs is a single kernel launch. When G is kept
on the CPU (too large for VRAM) it is streamed in byte-row chunks.

All inputs/outputs are float64 except the transposed float32 copy of Q (K x N)
that the kernels read.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import threading

import torch

_cv_stream_tls = threading.local()


@contextmanager
def cv_stream_hash_mask(seed: int, n_folds: int, fold: int) -> Iterator[None]:
    """Masks SplitMix64 hash-fold entries on-the-fly when streaming CPU ``G`` chunks to CUDA."""
    prev = getattr(_cv_stream_tls, "mask", None)
    _cv_stream_tls.mask = (int(seed), int(n_folds), int(fold))
    try:
        yield
    finally:
        _cv_stream_tls.mask = prev


def _iter_chunks(G: torch.Tensor, M: int, chunk_size: int,
                 device: torch.device) -> Iterator[tuple[torch.Tensor, int, int]]:
    """Yield (packed rows on device, first SNP, number of SNPs)."""
    if G.device.type == "cuda":
        yield G, 0, M
        return
    mask_cfg = getattr(_cv_stream_tls, "mask", None)
    masked_cnt = torch.zeros(1, dtype=torch.int64, device=device) if mask_cfg is not None else None
    rows_per_chunk = max(1, chunk_size // 4)
    n_rows = (M + 3) // 4
    for r0 in range(0, n_rows, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, n_rows)
        m0 = r0 * 4
        m1 = min(r1 * 4, M)
        Gc = G[r0:r1].to(device, non_blocking=True)
        if mask_cfg is not None:
            torch.ops.fused_kernel.cv_mask_hash(
                Gc, m0, m1 - m0, mask_cfg[0], mask_cfg[1], mask_cfg[2], masked_cnt
            )
        yield Gc, m0, m1 - m0


def frequencies(G: torch.Tensor, M: int, chunk_size: int, device: torch.device) -> torch.Tensor:
    """Allele frequencies (float32, length M) straight from the packed matrix."""
    f = torch.zeros(M, dtype=torch.float32, device=device)
    for Gc, m0, mc in _iter_chunks(G, M, chunk_size, device):
        torch.ops.fused_kernel.freq(Gc, m0, mc, f)
    return f


def qt_float(Q: torch.Tensor) -> torch.Tensor:
    """Transposed float32 copy of Q (K x N) as read by the kernels."""
    return Q.t().to(torch.float32).contiguous()


def q_grad_hess(G: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, M: int,
                XtX: torch.Tensor, Xtz: torch.Tensor, chunk_size: int) -> None:
    """Q-side gradient (N x K) and Hessian (N x K x K), written into XtX/Xtz."""
    XtX.zero_()
    Xtz.zero_()
    Qt = qt_float(Q)
    P = P.contiguous()
    for Gc, m0, mc in _iter_chunks(G, M, chunk_size, P.device):
        torch.ops.fused_kernel.q_grad_hess(Gc, P, Qt, m0, mc, XtX, Xtz)


def p_grad_hess(G: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, M: int,
                XtX: torch.Tensor, Xtz: torch.Tensor, chunk_size: int) -> None:
    """P-side gradient (M x K) and Hessian (M x K x K), written into XtX/Xtz."""
    Qt = qt_float(Q)
    P = P.contiguous()
    for Gc, m0, mc in _iter_chunks(G, M, chunk_size, P.device):
        torch.ops.fused_kernel.p_grad_hess(Gc, P, Qt, m0, mc, XtX, Xtz)


def loglik_tensor(G: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, M: int,
                  chunk_size: int) -> torch.Tensor:
    """Log-likelihood as a 0-d float64 CUDA tensor (no host sync)."""
    out = torch.zeros(1, dtype=torch.float64, device=P.device)
    # hi/lo float split of Q^T (2K x N); see the loglik kernel for why.
    QtD = Q.t().to(torch.float64)
    hi = QtD.to(torch.float32)
    Qt = torch.cat([hi, (QtD - hi.to(torch.float64)).to(torch.float32)], 0).contiguous()
    P = P.contiguous()
    for Gc, m0, mc in _iter_chunks(G, M, chunk_size, P.device):
        torch.ops.fused_kernel.loglik(Gc, P, Qt, m0, mc, out)
    return out[0]


def loglik(G: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, M: int,
           chunk_size: int) -> float:
    """Log-likelihood as a Python float."""
    return float(loglik_tensor(G, P, Q, M, chunk_size).item())


_SVD_L_BUCKETS = (20, 24, 28, 32, 40, 48, 64)


def svd_rank_bucket(L: int) -> int:
    """Padded rank (multiple of 4) used by the fused SVD kernels."""
    for b in _SVD_L_BUCKETS:
        if L <= b:
            return b
    return ((L + 3) // 4) * 4


def _pad_cols(X: torch.Tensor, Lp: int) -> torch.Tensor:
    X = X.to(torch.float32)
    if X.size(1) == Lp:
        return X.contiguous()
    out = torch.zeros((X.size(0), Lp), dtype=torch.float32, device=X.device)
    out[:, :X.size(1)] = X
    return out


def svd_xv(G: torch.Tensor, f: torch.Tensor, scale: torch.Tensor | None, V: torch.Tensor,
           M: int, chunk_size: int) -> torch.Tensor:
    """scale[:, None] * (Xc @ V) for the centred genotypes Xc (M x N); returns M x L float32."""
    L = V.size(1)
    Lp = svd_rank_bucket(L)
    Vp = _pad_cols(V, Lp)
    sc = scale.to(torch.float32).contiguous() if scale is not None else torch.empty(0, dtype=torch.float32, device=V.device)
    f32 = f.to(torch.float32).contiguous()
    out = torch.empty((M, Lp), dtype=torch.float32, device=V.device)
    for Gc, m0, mc in _iter_chunks(G, M, chunk_size, V.device):
        torch.ops.fused_kernel.svd_xv(Gc, f32, sc, Vp, m0, mc, out)
    return out[:, :L]


def svd_xtu(G: torch.Tensor, f: torch.Tensor, scale: torch.Tensor | None, U: torch.Tensor,
            M: int, N: int, chunk_size: int) -> torch.Tensor:
    """Xc^T @ (scale[:, None] * U) for the centred genotypes Xc (M x N); returns N x L float32."""
    L = U.size(1)
    Lp = svd_rank_bucket(L)
    Up = _pad_cols(U, Lp)
    sc = scale.to(torch.float32).contiguous() if scale is not None else torch.empty(0, dtype=torch.float32, device=U.device)
    f32 = f.to(torch.float32).contiguous()
    out = torch.zeros((N, Lp), dtype=torch.float64, device=U.device)
    for Gc, m0, mc in _iter_chunks(G, M, chunk_size, U.device):
        torch.ops.fused_kernel.svd_xtu(Gc, f32, sc, Up, m0, mc, out)
    return out[:, :L].to(torch.float32)


def em_stats(G: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, M: int,
             A: torch.Tensor, B: torch.Tensor, T: torch.Tensor, chunk_size: int,
             counts: torch.Tensor | None = None) -> None:
    """
    Adam-EM sufficient statistics: A, B (M x K) written; T (N x K) zeroed then summed.
    If ``counts`` (N, float64) is given it is zeroed and receives the number of
    observed genotypes per individual.
    """
    T.zero_()
    if counts is None:
        counts = torch.empty(0, dtype=torch.float64, device=P.device)
    else:
        counts.zero_()
    Qt = qt_float(Q)
    P = P.contiguous()
    for Gc, m0, mc in _iter_chunks(G, M, chunk_size, P.device):
        torch.ops.fused_kernel.em_stats(Gc, P, Qt, m0, mc, A, B, T, counts)


def cv_row_counts(G: torch.Tensor, M: int, chunk_size: int, device: torch.device) -> torch.Tensor:
    """Per-SNP non-missing genotype counts (int64, length M) on ``device``."""
    counts = torch.zeros(M, dtype=torch.int64, device=device)
    for Gc, m0, mc in _iter_chunks(G, M, chunk_size, device):
        torch.ops.fused_kernel.cv_row_counts(Gc, m0, mc, counts)
    return counts


def cv_non_missing_flat_i32(
    G: torch.Tensor,
    row_counts: torch.Tensor,
    n_non_missing: int,
    M: int,
    chunk_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Row-major ascending int32 flat indices where genotype != 3, on ``device``."""
    out = torch.empty(n_non_missing, dtype=torch.int32, device=device)
    if n_non_missing == 0:
        return out
    row_offsets = torch.cumsum(row_counts, dim=0)
    for Gc, m0, mc in _iter_chunks(G, M, chunk_size, device):
        torch.ops.fused_kernel.cv_compact_non_missing_i32(Gc, row_offsets, m0, mc, out)
    return out


def cv_mask_entries(G: torch.Tensor, flat_entries: torch.Tensor, saved_values: torch.Tensor) -> None:
    """Atomically masks ``flat_entries`` in CUDA packed ``G`` to 3, writing original genotypes into ``saved_values``."""
    torch.ops.fused_kernel.cv_mask_entries(G, flat_entries.contiguous(), saved_values)


def cv_restore_entries(G: torch.Tensor, flat_entries: torch.Tensor, saved_values: torch.Tensor) -> None:
    """Atomically restores ``saved_values`` at ``flat_entries`` in CUDA packed ``G``."""
    torch.ops.fused_kernel.cv_restore_entries(G, flat_entries.contiguous(), saved_values.contiguous())


def cv_deviance_entries(
    saved_values: torch.Tensor,
    flat_entries: torch.Tensor,
    P: torch.Tensor,
    Q: torch.Tensor,
    N: int,
) -> float:
    """Squared binomial deviance sum over ``flat_entries`` in double precision on CUDA."""
    if flat_entries.numel() == 0:
        return 0.0
    P64 = P.to(dtype=torch.float64).contiguous()
    Q64 = Q.to(dtype=torch.float64).contiguous()
    out = torch.zeros(1, dtype=torch.float64, device=P64.device)
    torch.ops.fused_kernel.cv_deviance_entries(
        saved_values.contiguous(),
        flat_entries.contiguous(),
        P64,
        Q64,
        N,
        out,
    )
    return float(out.item())


def cv_mask_hash(
    G: torch.Tensor,
    M: int,
    seed: int,
    n_folds: int,
    fold: int,
    chunk_size: int,
    device: torch.device,
) -> int:
    """
    Masks SplitMix64 hash-assigned entries of ``fold`` to 3 in-place (on CUDA ``G``,
    or chunk-streamed if ``G`` lives on CPU), returning the number of masked entries.
    """
    masked = torch.zeros(1, dtype=torch.int64, device=device)
    if G.device.type == "cuda":
        torch.ops.fused_kernel.cv_mask_hash(G, 0, M, seed, n_folds, fold, masked)
        return int(masked.item())

    rows_per_chunk = max(1, chunk_size // 4)
    n_rows = (M + 3) // 4
    for r0 in range(0, n_rows, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, n_rows)
        m0 = r0 * 4
        m1 = min(r1 * 4, M)
        Gc = G[r0:r1].to(device, non_blocking=True)
        torch.ops.fused_kernel.cv_mask_hash(Gc, m0, m1 - m0, seed, n_folds, fold, masked)
        G[r0:r1].copy_(Gc.cpu())
    return int(masked.item())


def cv_deviance_hash(
    G: torch.Tensor,
    P: torch.Tensor,
    Q: torch.Tensor,
    M: int,
    seed: int,
    n_folds: int,
    fold: int,
    chunk_size: int,
) -> float:
    """Double-precision squared binomial deviance sum over SplitMix64 hash-assigned entries of ``fold``."""
    P64 = P.to(dtype=torch.float64).contiguous()
    Q64 = Q.to(dtype=torch.float64).contiguous()
    out = torch.zeros(1, dtype=torch.float64, device=P64.device)
    for Gc, m0, mc in _iter_chunks(G, M, chunk_size, P64.device):
        torch.ops.fused_kernel.cv_deviance_hash(Gc, P64, Q64, m0, mc, seed, n_folds, fold, out)
    return float(out.item())
