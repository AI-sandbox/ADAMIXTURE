from __future__ import annotations

import gc
import logging
import sys
from argparse import Namespace
from typing import TYPE_CHECKING, Any

import numpy as np

from ..model.br_qn import polish_sqp_qn
from .compat import Device, is_torch_loaded, require_torch
from .utils import ensure_packed, get_available_cpu_memory_bytes
from .utils_c import (
    deviance_squared_sum,
    deviance_squared_sum_i32,
    mask_entries_i32,
    mask_entries_i64,
    restore_entries_i32,
    restore_entries_i64,
    tools,
)

if TYPE_CHECKING:
    import torch

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

_STREAMING_CV_TARGET_ENTRIES = 10_000_000
_CUDA_CV_ENTRY_CHUNK = 16_000_000
_HASH_CONST_1 = np.uint64(0x9E3779B97F4A7C15)
_HASH_CONST_2 = np.uint64(0xBF58476D1CE4E5B9)
_HASH_CONST_3 = np.uint64(0x94D049BB133111EB)


def _shuffle_non_missing(non_missing_flat: np.ndarray, seed: int) -> np.ndarray:
    """
    Description:
    Returns a shuffled copy of non-missing genotype flat indices.

    Args:
        non_missing_flat (np.ndarray): 1-D array of flat indices where genotype != 3.
        seed (int): Random seed for reproducibility.

    Returns:
        np.ndarray: Shuffled flat indices.
    """
    rng = np.random.default_rng(seed)
    shuffled = non_missing_flat.copy()
    rng.shuffle(shuffled)
    return shuffled


def _streaming_rows_per_chunk(N: int) -> int:
    """
    Description:
    Returns the number of genotype rows to scan per streaming CV chunk.

    Args:
        N (int): Number of individuals.

    Returns:
        int: Number of SNP rows per chunk.
    """
    return max(1, _STREAMING_CV_TARGET_ENTRIES // N)


def _hash_fold_mask(flat_entries: np.ndarray, seed: int, n_folds: int, fold: int) -> np.ndarray:
    """
    Description:
    Returns a boolean mask selecting entries assigned to one CV fold by a deterministic hash.

    Args:
        flat_entries (np.ndarray): 1-D array of flat genotype indices.
        seed (int): Random seed used to change the deterministic fold assignment.
        n_folds (int): Number of cross-validation folds.
        fold (int): Fold index to select.

    Returns:
        np.ndarray: Boolean mask indicating which entries belong to the requested fold.
    """
    hashed = flat_entries.astype(np.uint64, copy=False) + np.uint64(seed) + _HASH_CONST_1
    hashed ^= hashed >> np.uint64(30)
    hashed *= _HASH_CONST_2
    hashed ^= hashed >> np.uint64(27)
    hashed *= _HASH_CONST_3
    hashed ^= hashed >> np.uint64(31)
    return (hashed % np.uint64(n_folds)) == np.uint64(fold)


def _iter_non_missing_flat_chunks(G: np.ndarray, N: int, M: int | None = None):
    """
    Description:
    Yields chunks of non-missing genotype flat indices without materializing all entries.

    Args:
        G (np.ndarray): Unpacked or packed genotype matrix (uint8).
        N (int): Number of individuals.

    Returns:
        Iterator[np.ndarray]: Chunks of flat indices where genotype != 3.
    """
    M = G.shape[0] if M is None else M
    G = ensure_packed(G, M)
    rows_per_chunk = _streaming_rows_per_chunk(N)
    for row_start in range(0, M, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, M)
        local = np.flatnonzero(tools.unpack_block(G, row_start, row_end).ravel() != 3)
        if local.size:
            yield local.astype(np.int64, copy=False) + row_start * N


def _count_non_missing_streaming(G: np.ndarray, N: int, M: int | None = None) -> int:
    """
    Description:
    Counts non-missing genotype entries directly from 2-bit packed genotypes.

    Args:
        G (np.ndarray): Genotype matrix (M x N or ceil(M/4) x N, uint8).
        N (int): Number of individuals.

    Returns:
        int: Number of genotype entries where genotype != 3.
    """
    M = G.shape[0] if M is None else M
    G = ensure_packed(G, M)
    if M <= 0 or N <= 0:
        return 0
    return int(tools.count_non_missing_packed(G, M, N))


def _build_hashed_fold_entries(
    G: np.ndarray,
    N: int,
    n_folds: int,
    fold: int,
    seed: int,
    M: int | None = None,
) -> np.ndarray:
    """
    Description:
    Builds the held-out flat indices for one CV fold using streaming deterministic hashing.

    Args:
        G (np.ndarray): Unpacked or packed genotype matrix (uint8).
        N (int): Number of individuals.
        n_folds (int): Number of cross-validation folds.
        fold (int): Fold index to build.
        seed (int): Random seed used to change the deterministic fold assignment.

    Returns:
        np.ndarray: Flat genotype indices assigned to the requested fold.
    """
    chunks = [
        flat_entries[_hash_fold_mask(flat_entries, seed, n_folds, fold)]
        for flat_entries in _iter_non_missing_flat_chunks(G, N, M)
    ]
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)


def _polish_fold(
    G: np.ndarray,
    P_init: np.ndarray,
    Q_init: np.ndarray,
    M: int,
    N: int,
    K: int,
    q_block: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Description:
    Runs five SQP + ZAL quasi-Newton polishing iterations on CPU,
    warm-started from the global P and Q estimates.
    """
    return polish_sqp_qn(
        G,
        P_init,
        Q_init,
        M,
        N,
        K,
        n_iters=5,
        Q_hist=3,
        q_block=q_block,
    )


def _resolve_cv_device(device: Any, G: Any, P_global: Any, Q_global: Any) -> Device:
    """Resolve target CV device, auto-detecting CUDA tensors when ``device`` is omitted."""
    if device is not None:
        return device if isinstance(device, Device) else Device(device)
    if is_torch_loaded():
        for obj in (G, P_global, Q_global):
            dev = getattr(obj, "device", None)
            if dev is not None and getattr(dev, "type", None) == "cuda":
                return Device(dev)
    return Device("cpu")


def _as_torch_device(dev_obj: Any) -> "torch.device":
    """Return a concrete ``torch.device`` (with resolved CUDA device index)."""
    torch = require_torch()
    raw = dev_obj.torch_device if hasattr(dev_obj, "torch_device") else dev_obj
    td = raw if isinstance(raw, torch.device) else torch.device(str(raw))
    if td.type == "cuda" and td.index is None:
        td = torch.device("cuda", torch.cuda.current_device())
    return td


def _run_cross_validation_cpu(
    args: Namespace,
    G: Any,
    N: int,
    M: int,
    K: int,
    P_global: Any,
    Q_global: Any,
    q_block: int | None = None,
) -> float:
    """CPU implementation of v-fold genotype entry cross-validation."""
    if hasattr(P_global, "cpu"):
        P_global = P_global.detach().cpu().numpy()
    if hasattr(Q_global, "cpu"):
        Q_global = Q_global.detach().cpu().numpy()
    if hasattr(G, "cpu"):
        G = np.ascontiguousarray(G.detach().cpu().numpy(), dtype=np.uint8)
    if G.shape != (M, N) and G.shape != ((M + 3) // 4, N):
        raise ValueError(f"CV requires genotype shape {(M, N)} or {((M + 3) // 4, N)}, got {G.shape}.")

    G = ensure_packed(G, M)
    n_folds = int(args.cv)
    n_non_missing = _count_non_missing_streaming(G, N, M)
    if n_non_missing == 0:
        raise ValueError("No non-missing genotypes available for cross-validation.")

    avail_mem = get_available_cpu_memory_bytes()
    use_streaming_folds = (
        (M * N > np.iinfo(np.int32).max)
        or (n_non_missing * 4 > int(0.4 * avail_mem))
    )
    shuffled = None
    if not use_streaming_folds:
        try:
            shuffled = np.empty(n_non_missing, dtype=np.int32)
            pos = 0
            for local_chunk in _iter_non_missing_flat_chunks(G, N, M):
                end_pos = pos + local_chunk.size
                shuffled[pos:end_pos] = local_chunk
                pos = end_pos
            np.random.default_rng(int(args.seed)).shuffle(shuffled)
        except MemoryError:
            log.warning("    CPU out of memory buffering CV fold indices; switching to streaming hash folds.")
            shuffled = None
            use_streaming_folds = True
            gc.collect()

    cv_sum = 0.0
    for fold in range(n_folds):
        if use_streaming_folds:
            held_out_entries = _build_hashed_fold_entries(G, N, n_folds, fold, int(args.seed), M)
        else:
            held_out_entries = np.sort(shuffled[fold::n_folds])
        if held_out_entries.size == 0:
            if use_streaming_folds:
                del held_out_entries
            continue

        if held_out_entries.dtype == np.int32:
            saved_values = np.empty(held_out_entries.size, dtype=np.uint8)
            mask_entries_i32(G, held_out_entries, saved_values, N)
            try:
                P_cv, Q_cv = _polish_fold(G, P_global, Q_global, M, N, K, q_block=q_block)
            finally:
                restore_entries_i32(G, held_out_entries, saved_values, N)

            fold_sum = deviance_squared_sum_i32(
                saved_values,
                held_out_entries,
                np.ascontiguousarray(P_cv, dtype=np.float64),
                np.ascontiguousarray(Q_cv, dtype=np.float64),
                N,
            )
            cv_sum += fold_sum
            del saved_values, P_cv, Q_cv
        else:
            saved_values = np.empty(held_out_entries.size, dtype=np.uint8)
            mask_entries_i64(G, held_out_entries, saved_values, N)
            try:
                P_cv, Q_cv = _polish_fold(G, P_global, Q_global, M, N, K, q_block=q_block)
            finally:
                restore_entries_i64(G, held_out_entries, saved_values, N)

            fold_sum = deviance_squared_sum(
                saved_values,
                held_out_entries,
                np.ascontiguousarray(P_cv, dtype=np.float64),
                np.ascontiguousarray(Q_cv, dtype=np.float64),
                N,
            )
            cv_sum += fold_sum
            del saved_values, P_cv, Q_cv
        if use_streaming_folds:
            del held_out_entries
        gc.collect()

    cv_index = cv_sum / float(n_non_missing)
    return cv_index


def _cuda_mask_entries_chunked(
    G_cuda: "torch.Tensor",
    held_out_cpu: np.ndarray,
    saved_cpu: np.ndarray,
    torch_dev: "torch.device",
) -> int:
    """Masks held-out entries on CUDA ``G_cuda`` in bounded VRAM slices, returning count masked."""
    torch = require_torch()
    from ..model import fused_gpu

    total = int(held_out_cpu.size)
    masked_so_far = 0
    for s in range(0, total, _CUDA_CV_ENTRY_CHUNK):
        e = min(s + _CUDA_CV_ENTRY_CHUNK, total)
        entries_gpu = torch.from_numpy(held_out_cpu[s:e]).to(torch_dev)
        saved_gpu = torch.empty(e - s, dtype=torch.uint8, device=torch_dev)
        fused_gpu.cv_mask_entries(G_cuda, entries_gpu, saved_gpu)
        saved_cpu[s:e] = saved_gpu.cpu().numpy()
        masked_so_far = e
        del entries_gpu, saved_gpu
    return masked_so_far


def _cuda_restore_entries_chunked(
    G_cuda: "torch.Tensor",
    held_out_cpu: np.ndarray,
    saved_cpu: np.ndarray,
    count: int,
    torch_dev: "torch.device",
) -> None:
    """Restores ``count`` masked entries on CUDA ``G_cuda`` in bounded VRAM slices."""
    if count <= 0:
        return
    torch = require_torch()
    from ..model import fused_gpu
    from . import utils

    try:
        for s in range(0, count, _CUDA_CV_ENTRY_CHUNK):
            e = min(s + _CUDA_CV_ENTRY_CHUNK, count)
            entries_gpu = torch.from_numpy(held_out_cpu[s:e]).to(torch_dev)
            saved_gpu = torch.from_numpy(saved_cpu[s:e]).to(torch_dev)
            fused_gpu.cv_restore_entries(G_cuda, entries_gpu, saved_gpu)
            del entries_gpu, saved_gpu
    except RuntimeError as exc:
        if not utils.is_gpu_oom(exc):
            raise
        # Extreme OOM fallback: free cache and restore via host buffer so G_cuda is never left dirty.
        utils.clear_device_cache(torch_dev)
        G_host = G_cuda.detach().cpu().numpy()
        if held_out_cpu.dtype == np.int32:
            restore_entries_i32(G_host, held_out_cpu[:count], saved_cpu[:count], G_cuda.size(1))
        else:
            restore_entries_i64(G_host, held_out_cpu[:count], saved_cpu[:count], G_cuda.size(1))
        G_cuda.copy_(torch.from_numpy(G_host))


def _cuda_deviance_entries_chunked(
    saved_cpu: np.ndarray,
    held_out_cpu: np.ndarray,
    P_cv: "torch.Tensor",
    Q_cv: "torch.Tensor",
    N: int,
    torch_dev: "torch.device",
) -> float:
    """Computes squared binomial deviance sum on CUDA in bounded VRAM slices."""
    torch = require_torch()
    from ..model import fused_gpu

    total = int(held_out_cpu.size)
    fold_sum = 0.0
    for s in range(0, total, _CUDA_CV_ENTRY_CHUNK):
        e = min(s + _CUDA_CV_ENTRY_CHUNK, total)
        entries_gpu = torch.from_numpy(held_out_cpu[s:e]).to(torch_dev)
        saved_gpu = torch.from_numpy(saved_cpu[s:e]).to(torch_dev)
        fold_sum += fused_gpu.cv_deviance_entries(saved_gpu, entries_gpu, P_cv, Q_cv, N)
        del entries_gpu, saved_gpu
    return fold_sum


def _execute_cuda_cv(
    args: Namespace,
    G_tensor: "torch.Tensor",
    N: int,
    M: int,
    K: int,
    P_init_gpu: "torch.Tensor",
    Q_init_gpu: "torch.Tensor",
    dev_obj: Device,
    chunk_size: int,
    threads_per_block: int,
) -> float:
    """Executes all CV folds using CUDA BR-QN polishing (with ``G_tensor`` on CUDA or streamed from CPU)."""
    torch = require_torch()
    from ..model import fused_gpu
    from ..model.br_qn_gpu import polish_sqp_qn_gpu
    from . import utils

    torch_dev = _as_torch_device(dev_obj)
    n_folds = int(args.cv)
    seed = int(args.seed)
    fused_ok = utils.fused_enabled(G_tensor, K)

    if M <= 0 or N <= 0:
        n_non_missing = 0
        row_counts_gpu = None
    elif G_tensor.device.type == "cpu":
        n_non_missing = _count_non_missing_streaming(G_tensor.numpy(), N, M)
        row_counts_gpu = None
    elif fused_ok:
        row_counts_gpu = fused_gpu.cv_row_counts(G_tensor, M, chunk_size, torch_dev)
        n_non_missing = int(row_counts_gpu.sum().item())
    else:
        n_non_missing = _count_non_missing_streaming(G_tensor.detach().cpu().numpy(), N, M)
        row_counts_gpu = None

    if n_non_missing == 0:
        raise ValueError("No non-missing genotypes available for cross-validation.")

    avail_mem = get_available_cpu_memory_bytes()
    use_streaming_folds = (
        (M * N > np.iinfo(np.int32).max)
        or (n_non_missing > _STREAMING_CV_TARGET_ENTRIES)
        or (n_non_missing * 4 > int(0.4 * avail_mem))
    )

    shuffled = None
    if not use_streaming_folds:
        try:
            if n_non_missing == M * N:
                shuffled = np.arange(M * N, dtype=np.int32)
            elif fused_ok:
                if row_counts_gpu is None:
                    row_counts_gpu = fused_gpu.cv_row_counts(G_tensor, M, chunk_size, torch_dev)
                flat_gpu = fused_gpu.cv_non_missing_flat_i32(
                    G_tensor, row_counts_gpu, n_non_missing, M, chunk_size, torch_dev
                )
                shuffled = flat_gpu.cpu().numpy()
                del flat_gpu
            else:
                G_cpu_view = G_tensor.numpy() if G_tensor.device.type == "cpu" else G_tensor.detach().cpu().numpy()
                shuffled = np.empty(n_non_missing, dtype=np.int32)
                pos = 0
                for local_chunk in _iter_non_missing_flat_chunks(G_cpu_view, N, M):
                    end_pos = pos + local_chunk.size
                    shuffled[pos:end_pos] = local_chunk
                    pos = end_pos
            np.random.default_rng(seed).shuffle(shuffled)
        except (MemoryError, RuntimeError) as exc:
            if not (isinstance(exc, MemoryError) or utils.is_cpu_memory_error(exc) or utils.is_gpu_oom(exc)):
                raise
            log.warning("    Out of memory buffering CV fold indices; switching to streaming hash folds.")
            shuffled = None
            use_streaming_folds = True
            gc.collect()
            if utils.is_gpu_oom(exc):
                utils.clear_device_cache(dev_obj)
    del row_counts_gpu

    cv_sum = 0.0

    # Zero-extra-peak hash-fold path:
    # - CUDA-resident G: keep clean packed backup in host RAM (+0 B extra VRAM, +0 B over initial read_data RAM).
    # - Host-streamed G: mask chunks on-the-fly in _iter_chunks (+0 B extra RAM, +0 B extra VRAM).
    if use_streaming_folds and fused_ok:
        if G_tensor.device.type == "cuda":
            G_clean = G_tensor.detach().cpu()
            try:
                for fold in range(n_folds):
                    dirty = False
                    P_cv = Q_cv = None
                    try:
                        dirty = True
                        n_masked = fused_gpu.cv_mask_hash(
                            G_tensor, M, seed, n_folds, fold, chunk_size, torch_dev
                        )
                        if n_masked == 0:
                            dirty = False
                            continue
                        P_cv, Q_cv = polish_sqp_qn_gpu(
                            G_tensor,
                            P_init_gpu,
                            Q_init_gpu,
                            M,
                            N,
                            K,
                            torch_dev,
                            chunk_size,
                            threads_per_block,
                            n_iters=5,
                            Q_hist=3,
                        )
                    finally:
                        if dirty:
                            G_tensor.copy_(G_clean)

                    cv_sum += fused_gpu.cv_deviance_hash(
                        G_tensor, P_cv, Q_cv, M, seed, n_folds, fold, chunk_size
                    )
                    del P_cv, Q_cv
            finally:
                del G_clean
            return cv_sum / float(n_non_missing)

        for fold in range(n_folds):
            with fused_gpu.cv_stream_hash_mask(seed, n_folds, fold):
                P_cv, Q_cv = polish_sqp_qn_gpu(
                    G_tensor,
                    P_init_gpu,
                    Q_init_gpu,
                    M,
                    N,
                    K,
                    torch_dev,
                    chunk_size,
                    threads_per_block,
                    n_iters=5,
                    Q_hist=3,
                )
            cv_sum += fused_gpu.cv_deviance_hash(
                G_tensor, P_cv, Q_cv, M, seed, n_folds, fold, chunk_size
            )
            del P_cv, Q_cv
        return cv_sum / float(n_non_missing)

    # Standard shuffled int32 folds (or low-RAM / unfused streaming hash fallback).
    for fold in range(n_folds):
        if use_streaming_folds:
            G_cpu_src = G_tensor.numpy() if G_tensor.device.type == "cpu" else G_tensor.detach().cpu().numpy()
            held_out_entries = _build_hashed_fold_entries(G_cpu_src, N, n_folds, fold, seed, M)
        else:
            held_out_entries = np.ascontiguousarray(shuffled[fold::n_folds], dtype=np.int32)

        if held_out_entries.size == 0:
            del held_out_entries
            continue

        saved_values = np.empty(held_out_entries.size, dtype=np.uint8)
        P_cv = Q_cv = None

        if G_tensor.device.type == "cuda" and fused_ok:
            masked_count = 0
            try:
                masked_count = _cuda_mask_entries_chunked(
                    G_tensor, held_out_entries, saved_values, torch_dev
                )
                P_cv, Q_cv = polish_sqp_qn_gpu(
                    G_tensor,
                    P_init_gpu,
                    Q_init_gpu,
                    M,
                    N,
                    K,
                    torch_dev,
                    chunk_size,
                    threads_per_block,
                    n_iters=5,
                    Q_hist=3,
                )
            finally:
                _cuda_restore_entries_chunked(
                    G_tensor, held_out_entries, saved_values, masked_count, torch_dev
                )
        elif G_tensor.device.type == "cpu":
            G_np = G_tensor.numpy()
            if held_out_entries.dtype == np.int32:
                mask_entries_i32(G_np, held_out_entries, saved_values, N)
            else:
                mask_entries_i64(G_np, held_out_entries, saved_values, N)
            try:
                P_cv, Q_cv = polish_sqp_qn_gpu(
                    G_tensor,
                    P_init_gpu,
                    Q_init_gpu,
                    M,
                    N,
                    K,
                    torch_dev,
                    chunk_size,
                    threads_per_block,
                    n_iters=5,
                    Q_hist=3,
                )
            finally:
                if held_out_entries.dtype == np.int32:
                    restore_entries_i32(G_np, held_out_entries, saved_values, N)
                else:
                    restore_entries_i64(G_np, held_out_entries, saved_values, N)
        else:
            # Unfused (ADAMIXTURE_FUSED=0) with CUDA-resident G_tensor.
            G_np = G_tensor.detach().cpu().numpy().copy()
            if held_out_entries.dtype == np.int32:
                mask_entries_i32(G_np, held_out_entries, saved_values, N)
            else:
                mask_entries_i64(G_np, held_out_entries, saved_values, N)
            G_tensor.copy_(torch.from_numpy(G_np))
            try:
                P_cv, Q_cv = polish_sqp_qn_gpu(
                    G_tensor,
                    P_init_gpu,
                    Q_init_gpu,
                    M,
                    N,
                    K,
                    torch_dev,
                    chunk_size,
                    threads_per_block,
                    n_iters=5,
                    Q_hist=3,
                )
            finally:
                if held_out_entries.dtype == np.int32:
                    restore_entries_i32(G_np, held_out_entries, saved_values, N)
                else:
                    restore_entries_i64(G_np, held_out_entries, saved_values, N)
                G_tensor.copy_(torch.from_numpy(G_np))
            del G_np

        if fused_ok:
            fold_sum = _cuda_deviance_entries_chunked(
                saved_values, held_out_entries, P_cv, Q_cv, N, torch_dev
            )
        else:
            P_cv_np = np.ascontiguousarray(P_cv.detach().cpu().numpy(), dtype=np.float64)
            Q_cv_np = np.ascontiguousarray(Q_cv.detach().cpu().numpy(), dtype=np.float64)
            if held_out_entries.dtype == np.int32:
                fold_sum = deviance_squared_sum_i32(saved_values, held_out_entries, P_cv_np, Q_cv_np, N)
            else:
                fold_sum = deviance_squared_sum(saved_values, held_out_entries, P_cv_np, Q_cv_np, N)
            del P_cv_np, Q_cv_np

        cv_sum += fold_sum
        del saved_values, held_out_entries, P_cv, Q_cv

    return cv_sum / float(n_non_missing)


def _run_cross_validation_cuda(
    args: Namespace,
    G: Any,
    N: int,
    M: int,
    K: int,
    P_global: Any,
    Q_global: Any,
    q_block: int | None,
    dev_obj: Device,
    chunk_size: int | None,
    threads_per_block: int | None,
) -> float:
    """CUDA entry point for cross-validation with host-streaming and CPU OOM fallbacks."""
    torch = require_torch()
    from . import utils

    if tuple(G.shape) != (M, N) and tuple(G.shape) != ((M + 3) // 4, N):
        raise ValueError(f"CV requires genotype shape {(M, N)} or {((M + 3) // 4, N)}, got {tuple(G.shape)}.")

    if not utils._LOADED_EXTENSIONS:
        utils.load_extensions(dev_obj)
    torch_dev = _as_torch_device(dev_obj)
    eff_chunk_size = int(chunk_size if chunk_size is not None else getattr(args, "chunk_size", 8192))
    eff_tpb = int(threads_per_block if threads_per_block is not None else utils.get_tuning_params(dev_obj))

    if isinstance(G, np.ndarray):
        G_packed_np = np.ascontiguousarray(ensure_packed(G, M), dtype=np.uint8)
        G_tensor = torch.from_numpy(G_packed_np)
        G_tensor = utils.manage_gpu_memory(
            G_tensor,
            dev_obj,
            M,
            N,
            K,
            eff_chunk_size,
            "brqn",
            3,
            include_initialization=False,
        )
    elif G.size(0) == M and M > 1:
        G_packed_np = np.ascontiguousarray(ensure_packed(G.detach().cpu().numpy(), M), dtype=np.uint8)
        G_tensor = torch.from_numpy(G_packed_np)
        if G.device.type == "cuda":
            G_tensor = G_tensor.to(torch_dev)
    else:
        G_tensor = G if G.is_contiguous() else G.contiguous()
        if G_tensor.device.type == "cuda" and G_tensor.device != torch_dev:
            G_tensor = G_tensor.to(torch_dev)

    try:
        P_init_gpu = (
            P_global.detach().to(device=torch_dev, dtype=torch.float64)
            if isinstance(P_global, torch.Tensor)
            else torch.as_tensor(
                np.ascontiguousarray(P_global, dtype=np.float64),
                dtype=torch.float64,
                device=torch_dev,
            )
        )
        Q_init_gpu = (
            Q_global.detach().to(device=torch_dev, dtype=torch.float64)
            if isinstance(Q_global, torch.Tensor)
            else torch.as_tensor(
                np.ascontiguousarray(Q_global, dtype=np.float64),
                dtype=torch.float64,
                device=torch_dev,
            )
        )
    except RuntimeError as exc:
        if not utils.is_gpu_oom(exc):
            raise
        log.warning("    GPU out of memory allocating CV parameters; falling back to CPU cross-validation.")
        G_cpu_np = np.ascontiguousarray(G_tensor.detach().cpu().numpy(), dtype=np.uint8)
        del G_tensor
        gc.collect()
        utils.clear_device_cache(dev_obj)
        return _run_cross_validation_cpu(args, G_cpu_np, N, M, K, P_global, Q_global, q_block=q_block)

    try:
        return _execute_cuda_cv(
            args,
            G_tensor,
            N,
            M,
            K,
            P_init_gpu,
            Q_init_gpu,
            dev_obj,
            eff_chunk_size,
            eff_tpb,
        )
    except RuntimeError as exc:
        if not utils.is_gpu_oom(exc):
            raise
        if G_tensor.device.type == "cuda":
            log.warning("    GPU out of memory during cross-validation; streaming genotypes from CPU.")
            G_cpu_tensor = G_tensor.detach().cpu()
            del G_tensor
            gc.collect()
            utils.clear_device_cache(dev_obj)
            try:
                return _execute_cuda_cv(
                    args,
                    G_cpu_tensor,
                    N,
                    M,
                    K,
                    P_init_gpu,
                    Q_init_gpu,
                    dev_obj,
                    eff_chunk_size,
                    eff_tpb,
                )
            except RuntimeError as exc2:
                if not utils.is_gpu_oom(exc2):
                    raise
                G_cpu_np = np.ascontiguousarray(G_cpu_tensor.numpy(), dtype=np.uint8)
                del G_cpu_tensor
        else:
            G_cpu_np = np.ascontiguousarray(G_tensor.numpy(), dtype=np.uint8)
            del G_tensor

        log.warning("    GPU out of memory during cross-validation; falling back to CPU cross-validation.")
        P_cpu = np.ascontiguousarray(P_init_gpu.detach().cpu().numpy(), dtype=np.float64)
        Q_cpu = np.ascontiguousarray(Q_init_gpu.detach().cpu().numpy(), dtype=np.float64)
        del P_init_gpu, Q_init_gpu
        gc.collect()
        utils.clear_device_cache(dev_obj)
        return _run_cross_validation_cpu(args, G_cpu_np, N, M, K, P_cpu, Q_cpu, q_block=q_block)


def run_cross_validation(
    args: Namespace,
    G: "np.ndarray | torch.Tensor",
    N: int,
    M: int,
    K: int,
    P_global: "np.ndarray | torch.Tensor",
    Q_global: "np.ndarray | torch.Tensor",
    q_block: int | None = None,
    device: "str | Device | torch.device | None" = None,
    chunk_size: int | None = None,
    threads_per_block: int | None = None,
) -> float:
    """
    Description:
    Performs v-fold cross-validation on genotype entries. Each fold masks a random
    subset of non-missing entries, polishes P and Q from the global warm-start for
    5 SQP + ZAL quasi-Newton iterations, and scores via squared binomial deviance
    residuals. Runs natively on CUDA when ``device`` is CUDA (or when CUDA tensors
    are passed), and on CPU otherwise.

    Args:
        args (Namespace): Parsed command-line arguments (cv, seed, etc.).
        G (ndarray | Tensor): Unpacked (M x N) or 2-bit packed (ceil(M/4) x N) genotypes.
        N (int): Number of individuals.
        M (int): Number of SNPs.
        K (int): Number of ancestral populations.
        P_global (ndarray | Tensor): Global P matrix (M x K) from the main fit.
        Q_global (ndarray | Tensor): Global Q matrix (N x K) from the main fit.
        q_block (int | None): Q-Hessian tile size computed once for this K (CPU path).
        device (str | Device | torch.device | None): Target execution device.
        chunk_size (int | None): SNP chunk size for GPU kernels / host-to-GPU streaming.
        threads_per_block (int | None): Threads per block for GPU kernels.

    Returns:
        float: CV index (average squared deviance residual across all held-out entries).
    """
    dev_obj = _resolve_cv_device(device, G, P_global, Q_global)
    if dev_obj.type == "cuda":
        return _run_cross_validation_cuda(
            args,
            G,
            N,
            M,
            K,
            P_global,
            Q_global,
            q_block=q_block,
            dev_obj=dev_obj,
            chunk_size=chunk_size,
            threads_per_block=threads_per_block,
        )
    return _run_cross_validation_cpu(
        args,
        G,
        N,
        M,
        K,
        P_global,
        Q_global,
        q_block=q_block,
    )
