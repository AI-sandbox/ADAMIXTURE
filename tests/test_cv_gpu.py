"""CUDA Cross-Validation kernel, streaming, OOM-recovery, and CPU parity tests."""
from __future__ import annotations

from argparse import Namespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import adamixture  # noqa: E402
from adamixture.model import fused_gpu  # noqa: E402
from adamixture.model.br_qn import optimize_original, polish_sqp_qn  # noqa: E402
from adamixture.model.br_qn_gpu import polish_sqp_qn_gpu  # noqa: E402
from adamixture.src import cv, utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402
from adamixture.src.utils_c import (  # noqa: E402
    deviance_squared_sum,
    deviance_squared_sum_i32,
    mask_entries_i32,
    mask_entries_i64,
    restore_entries_i32,
    restore_entries_i64,
    tools,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


@pytest.fixture(scope="module")
def cuda_dev():
    dev_obj = Device("cuda")
    utils.load_extensions(dev_obj)
    if not utils._FUSED_AVAILABLE:
        pytest.skip("fused CUDA kernels unavailable")
    return dev_obj.torch_device


def _make_problem(M: int, N: int, K: int, seed: int, missing_rate: float = 0.08):
    rng = np.random.default_rng(seed)
    P = rng.uniform(0.08, 0.92, size=(M, K)).astype(np.float64)
    Q = rng.dirichlet(np.full(K, 1.5), size=N).astype(np.float64)
    G = rng.binomial(2, np.clip(P @ Q.T, 1e-4, 1.0 - 1e-4)).astype(np.uint8)
    if missing_rate > 0.0:
        G[rng.random((M, N)) < missing_rate] = 3
    # Ensure no sample is 100% missing
    for n in range(N):
        if np.all(G[:, n] == 3):
            G[0, n] = 1
    packed = np.ascontiguousarray(utils.ensure_packed(G, M), dtype=np.uint8)
    return G, packed, P, Q


@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("M,N", [(1, 1), (5, 17), (37, 31), (63, 257)])
def test_cuda_mask_restore_shared_bytes_and_words(cuda_dev, index_dtype, M, N):
    _, packed, _, _ = _make_problem(M, N, 3, seed=100 + M + N, missing_rate=0.05)
    rng = np.random.default_rng(77 + M + N)

    # Include dense clusters hitting all 4 SNPs of a byte and all 4 cols of a 32-bit word.
    forced = [r * N + c for r in range(min(M, 8)) for c in range(min(N, 8))]
    random_pick = rng.choice(M * N, size=max(1, (M * N) // 2), replace=False).tolist()
    entries_np = np.array(sorted(set(forced + random_pick)), dtype=index_dtype)
    rng.shuffle(entries_np)
    entries_np = np.ascontiguousarray(entries_np, dtype=index_dtype)

    cpu_packed = packed.copy()
    cpu_saved = np.empty(entries_np.size, dtype=np.uint8)
    if index_dtype == np.int32:
        mask_entries_i32(cpu_packed, entries_np, cpu_saved, N)
    else:
        mask_entries_i64(cpu_packed, entries_np, cpu_saved, N)

    gpu_packed = torch.from_numpy(packed.copy()).to(cuda_dev)
    entries_gpu = torch.from_numpy(entries_np).to(cuda_dev)
    gpu_saved = torch.empty(entries_np.size, dtype=torch.uint8, device=cuda_dev)

    fused_gpu.cv_mask_entries(gpu_packed, entries_gpu, gpu_saved)
    np.testing.assert_array_equal(gpu_saved.cpu().numpy(), cpu_saved)
    np.testing.assert_array_equal(gpu_packed.cpu().numpy(), cpu_packed)

    fused_gpu.cv_restore_entries(gpu_packed, entries_gpu, gpu_saved)
    np.testing.assert_array_equal(gpu_packed.cpu().numpy(), packed)


@pytest.mark.parametrize("M,N,chunk", [(1, 1, 8), (2, 13, 8), (5, 17, 4), (37, 31, 12), (259, 131, 64)])
@pytest.mark.parametrize("host_stream", [False, True])
def test_cuda_non_missing_compaction_parity(cuda_dev, M, N, chunk, host_stream):
    _, packed, _, _ = _make_problem(M, N, 2, seed=200 + M + N, missing_rate=0.15)
    expected_count = cv._count_non_missing_streaming(packed, N, M)
    expected_chunks = list(cv._iter_non_missing_flat_chunks(packed, N, M))
    expected_flat = (
        np.concatenate(expected_chunks).astype(np.int32)
        if expected_chunks
        else np.empty(0, dtype=np.int32)
    )

    G_t = torch.from_numpy(packed.copy())
    if not host_stream:
        G_t = G_t.to(cuda_dev)

    row_counts = fused_gpu.cv_row_counts(G_t, M, chunk, cuda_dev)
    assert int(row_counts.sum().item()) == expected_count

    flat_gpu = fused_gpu.cv_non_missing_flat_i32(G_t, row_counts, expected_count, M, chunk, cuda_dev)
    np.testing.assert_array_equal(flat_gpu.cpu().numpy(), expected_flat)


@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_cuda_deviance_and_hash_kernels_parity(cuda_dev, index_dtype):
    M, N, K = 73, 47, 4
    G_unpacked, packed, P, Q = _make_problem(M, N, K, seed=333, missing_rate=0.1)
    # Exercise extreme clamping near 0 and 1 as well
    P[0, :] = 1e-12
    P[1, :] = 1.0 - 1e-12

    non_missing = np.flatnonzero(G_unpacked.ravel() != 3).astype(index_dtype)
    saved = G_unpacked.ravel()[non_missing].astype(np.uint8)

    if index_dtype == np.int32:
        ref_dev = deviance_squared_sum_i32(saved, non_missing, P, Q, N)
    else:
        ref_dev = deviance_squared_sum(saved, non_missing, P, Q, N)

    gpu_dev = fused_gpu.cv_deviance_entries(
        torch.from_numpy(saved).to(cuda_dev),
        torch.from_numpy(non_missing).to(cuda_dev),
        torch.from_numpy(P).to(cuda_dev),
        torch.from_numpy(Q).to(cuda_dev),
        N,
    )
    assert gpu_dev == pytest.approx(ref_dev, rel=1e-13, abs=1e-12)

    # Also test SplitMix64 hash fold masking & deviance on both CUDA G and CPU-streamed G
    seed, n_folds = 42, 5
    P_gpu = torch.from_numpy(P).to(cuda_dev)
    Q_gpu = torch.from_numpy(Q).to(cuda_dev)
    for host_stream in (False, True):
        for fold in range(n_folds):
            cpu_entries = cv._build_hashed_fold_entries(packed, N, n_folds, fold, seed, M)
            cpu_copy = packed.copy()
            cpu_saved = np.empty(cpu_entries.size, dtype=np.uint8)
            mask_entries_i64(cpu_copy, cpu_entries, cpu_saved, N)
            cpu_hash_dev = deviance_squared_sum(cpu_saved, cpu_entries, P, Q, N)

            G_work = torch.from_numpy(packed.copy())
            if not host_stream:
                G_work = G_work.to(cuda_dev)
            n_masked = fused_gpu.cv_mask_hash(G_work, M, seed, n_folds, fold, 16, cuda_dev)
            assert n_masked == cpu_entries.size
            np.testing.assert_array_equal(G_work.cpu().numpy(), cpu_copy)

            G_clean = torch.from_numpy(packed.copy())
            if not host_stream:
                G_clean = G_clean.to(cuda_dev)
            gpu_hash_dev = fused_gpu.cv_deviance_hash(
                G_clean, P_gpu, Q_gpu, M, seed, n_folds, fold, 16
            )
            assert gpu_hash_dev == pytest.approx(cpu_hash_dev, rel=1e-13, abs=1e-12)


def test_polish_sqp_qn_gpu_matches_cpu(cuda_dev):
    M, N, K = 85, 43, 3
    _, packed, P0, Q0 = _make_problem(M, N, K, seed=404, missing_rate=0.05)
    P_init_gpu = torch.from_numpy(P0.copy()).to(cuda_dev)
    Q_init_gpu = torch.from_numpy(Q0.copy()).to(cuda_dev)
    G_gpu = torch.from_numpy(packed.copy()).to(cuda_dev)

    P_cpu, Q_cpu = polish_sqp_qn(packed.copy(), P0, Q0, M, N, K, n_iters=5, Q_hist=3)
    P_gpu, Q_gpu = polish_sqp_qn_gpu(
        G_gpu, P_init_gpu, Q_init_gpu, M, N, K, cuda_dev, chunk_size=32, threads_per_block=128, n_iters=5, Q_hist=3
    )

    # Inputs must not be mutated
    np.testing.assert_array_equal(P_init_gpu.cpu().numpy(), P0)
    np.testing.assert_array_equal(Q_init_gpu.cpu().numpy(), Q0)

    ll_cpu = tools.loglikelihood_packed(packed.ctypes.data, M, N, P_cpu, Q_cpu)
    ll_gpu = tools.loglikelihood_packed(
        packed.ctypes.data,
        M,
        N,
        np.ascontiguousarray(P_gpu.cpu().numpy(), dtype=np.float64),
        np.ascontiguousarray(Q_gpu.cpu().numpy(), dtype=np.float64),
    )
    assert abs(ll_gpu - ll_cpu) < 1e-2


def _make_converged_fit(M: int, N: int, K: int, seed: int, missing_rate: float = 0.04):
    """Generate a structured admixture problem and its converged global MLE warm-start."""
    rng = np.random.default_rng(seed)
    P_true = rng.beta(2.0, 2.0, size=(M, K)).astype(np.float64)
    Q_true = (
        np.eye(K, dtype=np.float64)[np.arange(N) % K] * 0.75
        + rng.dirichlet(np.ones(K), size=N).astype(np.float64) * 0.25
    )
    G = rng.binomial(2, P_true @ Q_true.T).astype(np.uint8)
    if missing_rate > 0.0:
        G[rng.random((M, N)) < missing_rate] = 3
    for n in range(N):
        if np.all(G[:, n] == 3):
            G[0, n] = 1
    packed = np.ascontiguousarray(utils.ensure_packed(G, M), dtype=np.uint8)
    P_fit, Q_fit = optimize_original(
        packed.copy(), P_true.copy(), Q_true.copy(), 150, K, M, N, 1e-5, 3, 5, verbose=False
    )
    return G, packed, P_fit, Q_fit


@pytest.mark.parametrize(
    "M,N,K,missing_rate,tol",
    [
        (41, 61, 2, 0.0, 1e-3),
        (257, 131, 4, 0.05, 1e-4),
        (503, 199, 5, 0.04, 1e-4),
        (301, 251, 17, 0.04, 1.5e-3),
    ],
)
def test_run_cross_validation_gpu_matches_cpu(cuda_dev, M, N, K, missing_rate, tol):
    G_unpacked, packed, P_fit, Q_fit = _make_converged_fit(
        M, N, K, seed=100 + M + N + K, missing_rate=missing_rate
    )
    args = Namespace(cv=5, seed=42)

    cv_cpu = cv.run_cross_validation(args, packed.copy(), N, M, K, P_fit, Q_fit)

    # 1. CUDA-resident packed G (auto-detected from CUDA tensor without explicit device=)
    G_cuda = torch.from_numpy(packed.copy()).to(cuda_dev)
    P_cuda = torch.from_numpy(P_fit.copy()).to(cuda_dev)
    Q_cuda = torch.from_numpy(Q_fit.copy()).to(cuda_dev)
    cv_gpu_resident = cv.run_cross_validation(args, G_cuda, N, M, K, P_cuda, Q_cuda)
    np.testing.assert_array_equal(G_cuda.cpu().numpy(), packed)
    assert cv_gpu_resident == pytest.approx(cv_cpu, rel=tol, abs=tol)

    # 2. Host-resident packed torch.Tensor streamed to CUDA with small chunk_size
    G_host = torch.from_numpy(packed.copy())
    cv_gpu_streamed = cv.run_cross_validation(
        args, G_host, N, M, K, P_fit, Q_fit, device="cuda", chunk_size=32, threads_per_block=128
    )
    np.testing.assert_array_equal(G_host.numpy(), packed)
    assert cv_gpu_streamed == pytest.approx(cv_gpu_resident, rel=1e-6, abs=1e-6)

    # 3. Unpacked NumPy array passed directly with device="gpu"
    G_unpacked_copy = G_unpacked.copy()
    cv_gpu_from_np = cv.run_cross_validation(
        args, G_unpacked_copy, N, M, K, P_fit, Q_fit, device="gpu", chunk_size=32
    )
    np.testing.assert_array_equal(G_unpacked_copy, G_unpacked)
    assert cv_gpu_from_np == pytest.approx(cv_gpu_resident, rel=1e-6, abs=1e-6)


def test_gpu_cv_streaming_hash_folds_parity(cuda_dev, monkeypatch):
    M, N, K = 263, 137, 4
    _, packed, P_fit, Q_fit = _make_converged_fit(M, N, K, seed=707, missing_rate=0.05)
    args = Namespace(cv=5, seed=99)

    # Force streaming hash folds via low available CPU memory
    monkeypatch.setattr(cv, "get_available_cpu_memory_bytes", lambda: 256)
    cv_cpu_hash = cv.run_cross_validation(args, packed.copy(), N, M, K, P_fit, Q_fit)

    # CUDA-resident G exercises the zero-index packed backup cv_mask_hash + cv_deviance_hash path
    G_cuda = torch.from_numpy(packed.copy()).to(cuda_dev)
    cv_gpu_hash_cuda = cv.run_cross_validation(args, G_cuda, N, M, K, P_fit, Q_fit, device="cuda")
    np.testing.assert_array_equal(G_cuda.cpu().numpy(), packed)
    assert cv_gpu_hash_cuda == pytest.approx(cv_cpu_hash, rel=1e-4, abs=1e-4)

    # CPU-resident G under tight CPU memory exercises the low-RAM streaming hash fallback
    G_host = torch.from_numpy(packed.copy())
    cv_gpu_hash_lowram = cv.run_cross_validation(
        args, G_host, N, M, K, P_fit, Q_fit, device="cuda", chunk_size=40
    )
    np.testing.assert_array_equal(G_host.numpy(), packed)
    assert cv_gpu_hash_lowram == pytest.approx(cv_gpu_hash_cuda, rel=1e-6, abs=1e-6)

    # CPU-resident G with normal RAM but M*N > int32_max threshold simulated via reactive MemoryError
    monkeypatch.undo()
    real_arange = cv.np.arange
    triggered = {"done": False}

    def fail_shuffle_alloc(*a, **kw):
        if not triggered["done"] and kw.get("dtype") == np.int32:
            triggered["done"] = True
            raise MemoryError("simulated index buffer OOM")
        return real_arange(*a, **kw)

    monkeypatch.setattr(cv.np, "arange", fail_shuffle_alloc)
    monkeypatch.setattr(
        fused_gpu,
        "cv_non_missing_flat_i32",
        lambda *a, **kw: (_ for _ in ()).throw(MemoryError("simulated compaction OOM")),
    )
    G_host2 = torch.from_numpy(packed.copy())
    cv_gpu_hash_host_backup = cv.run_cross_validation(
        args, G_host2, N, M, K, P_fit, Q_fit, device="cuda", chunk_size=40
    )
    monkeypatch.setattr(cv.np, "arange", real_arange)
    np.testing.assert_array_equal(G_host2.numpy(), packed)
    assert cv_gpu_hash_host_backup == pytest.approx(cv_gpu_hash_cuda, rel=1e-6, abs=1e-6)


def test_gpu_cv_oom_fallback_restores_g_and_succeeds(cuda_dev, monkeypatch):
    M, N, K = 259, 131, 4
    _, packed, P_fit, Q_fit = _make_converged_fit(M, N, K, seed=808, missing_rate=0.05)
    args = Namespace(cv=5, seed=17)

    expected = cv.run_cross_validation(args, packed.copy(), N, M, K, P_fit, Q_fit)

    # Simulate OOM whenever G is on CUDA during polishing -> should restore G, evict to CPU streaming, and succeed!
    import adamixture.model.br_qn_gpu as brqn_mod

    orig_polish = brqn_mod.polish_sqp_qn_gpu
    calls = []

    def oom_on_cuda_g(G_arg, *a, **kw):
        calls.append(G_arg.device.type)
        if G_arg.device.type == "cuda":
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return orig_polish(G_arg, *a, **kw)

    monkeypatch.setattr(brqn_mod, "polish_sqp_qn_gpu", oom_on_cuda_g)
    G_cuda = torch.from_numpy(packed.copy()).to(cuda_dev)
    val = cv.run_cross_validation(args, G_cuda, N, M, K, P_fit, Q_fit, device="cuda")
    assert calls[0] == "cuda" and "cpu" in calls
    np.testing.assert_array_equal(G_cuda.cpu().numpy(), packed)
    assert val == pytest.approx(expected, rel=1e-4, abs=1e-4)


def test_api_and_cli_gpu_cv_no_disk_reread(tmp_path, monkeypatch):
    from tests.config import DATA_DIR

    bed_path = str(DATA_DIR / "demo_data.bed")

    # 1. Programmatic API: GPU CV vs CPU CV
    _, _, cv_cpu = adamixture.run(
        bfile=bed_path, k=3, cv=3, seed=42, device="cpu", max_iter=15, max_als=30, als_starts=1, verbose=False
    )
    _, _, cv_gpu = adamixture.run(
        bfile=bed_path, k=3, cv=3, seed=42, device="gpu", max_iter=15, max_als=30, als_starts=1, verbose=False
    )
    assert cv_gpu["avg"] == pytest.approx(cv_cpu["avg"], rel=2e-3, abs=5e-4)

    # 2. main.py CLI path: verify read_data is called only ONCE (no disk reread for CV!)
    from adamixture.entry import parse_args
    from adamixture.src.main import main as run_main

    read_calls = []
    orig_read = utils.read_data

    def spy_read(*a, **kw):
        read_calls.append(True)
        return orig_read(*a, **kw)

    monkeypatch.setattr(utils, "read_data", spy_read)
    cli_args = parse_args([
        "--data_path", bed_path,
        "--save_dir", str(tmp_path),
        "--name", "gpu_cv_cli",
        "-k", "3",
        "--device", "gpu",
        "--max_iter", "10",
        "--max_als", "20",
        "--als_starts", "1",
        "--cv", "3",
    ])
    rc = run_main(cli_args, 0.0)
    assert rc == 0
    assert len(read_calls) == 1
