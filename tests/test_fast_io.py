from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from adamixture.src import utils
from adamixture.src.utils_c import tools


def _assert_matches_savetxt(mat: np.ndarray, out_file: Path, ref_file: Path, atol: float = 1e-6) -> None:
    with open(ref_file, "wb") as fh:
        np.savetxt(fh, mat, delimiter=" ", fmt="%.6f", newline="\n")
    raw_fast = out_file.read_bytes()
    raw_ref = ref_file.read_bytes()

    fast_lines = raw_fast.splitlines(keepends=True)
    ref_lines = raw_ref.splitlines(keepends=True)
    assert len(fast_lines) == len(ref_lines)
    for line in fast_lines:
        assert line.endswith(b"\n")
        body = line[:-1]
        if body:
            assert not body.startswith(b" ")
            assert not body.endswith(b" ")
            assert b"  " not in body

    if mat.size == 0:
        assert raw_fast == raw_ref
        return

    loaded_fast = np.loadtxt(out_file, dtype=np.float64, ndmin=2)
    loaded_ref = np.loadtxt(ref_file, dtype=np.float64, ndmin=2)
    assert loaded_fast.shape == mat.shape
    assert loaded_ref.shape == mat.shape

    nan_fast = np.isnan(loaded_fast)
    nan_ref = np.isnan(loaded_ref)
    assert np.array_equal(nan_fast, nan_ref)

    pos_inf_fast = np.isposinf(loaded_fast)
    pos_inf_ref = np.isposinf(loaded_ref)
    assert np.array_equal(pos_inf_fast, pos_inf_ref)

    neg_inf_fast = np.isneginf(loaded_fast)
    neg_inf_ref = np.isneginf(loaded_ref)
    assert np.array_equal(neg_inf_fast, neg_inf_ref)

    finite = np.isfinite(loaded_ref)
    assert np.array_equal(np.isfinite(loaded_fast), finite)
    if np.any(finite):
        np.testing.assert_allclose(loaded_fast[finite], loaded_ref[finite], rtol=1e-12, atol=atol + 1e-15)
        small_finite = finite & (np.abs(mat) < 1e9)
        if np.any(small_finite):
            np.testing.assert_allclose(loaded_fast[small_finite], mat[small_finite], rtol=0.0, atol=5.00001e-7)


@pytest.mark.parametrize("K", [1, 2, 3, 7, 19, 35])
def test_unit_interval_matrices_and_multi_k(tmp_path: Path, K: int) -> None:
    rng = np.random.default_rng(1234 + K)
    Q = rng.random((513, K), dtype=np.float64)
    Q /= Q.sum(axis=1, keepdims=True)
    P = rng.uniform(1e-5, 1.0 - 1e-5, size=(1027, K)).astype(np.float64)

    utils.write_outputs(Q, "sweep", K, tmp_path, P=P)

    q_path = tmp_path / f"sweep.{K}.Q"
    p_path = tmp_path / f"sweep.{K}.P"
    assert q_path.exists() and p_path.exists()

    _assert_matches_savetxt(Q, q_path, tmp_path / f"ref.{K}.Q")
    _assert_matches_savetxt(P, p_path, tmp_path / f"ref.{K}.P")


def test_write_outputs_no_freqs_noncontiguous_and_float32(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    base = rng.random((257, 6), dtype=np.float64)
    q_perm = base[:, [5, 2, 0, 4, 1, 3]]  # non-contiguous column permutation
    assert not q_perm.flags["C_CONTIGUOUS"]

    utils.write_outputs(q_perm, "nofreqs", 6, str(tmp_path), P=None)
    q_file = tmp_path / "nofreqs.6.Q"
    p_file = tmp_path / "nofreqs.6.P"
    assert q_file.exists()
    assert not p_file.exists()
    _assert_matches_savetxt(q_perm, q_file, tmp_path / "ref_nofreqs.6.Q")

    # float32 arrays (e.g. from MPS GPU .cpu().numpy()) and 1D vector
    q_f32 = rng.random((64, 4), dtype=np.float32)
    p_1d = rng.random((64,), dtype=np.float32)
    utils.write_outputs(q_f32, "f32run", 4, tmp_path, P=p_1d)
    _assert_matches_savetxt(q_f32.astype(np.float64), tmp_path / "f32run.4.Q", tmp_path / "ref_f32.Q")
    _assert_matches_savetxt(p_1d.astype(np.float64).reshape(-1, 1), tmp_path / "f32run.4.P", tmp_path / "ref_1d.P")


@pytest.mark.parametrize(
    "shape",
    [(0, 0), (0, 5), (5, 0), (1, 1), (1, 23), (23, 1), (17, 13)],
)
def test_odd_and_empty_shapes(tmp_path: Path, shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(42)
    mat = np.ascontiguousarray(rng.random(shape, dtype=np.float64))
    out_file = tmp_path / f"shape_{shape[0]}x{shape[1]}.txt"
    ref_file = tmp_path / f"ref_{shape[0]}x{shape[1]}.txt"
    tools.save_matrix_f6(mat, out_file)
    _assert_matches_savetxt(mat, out_file, ref_file)


def test_edge_cases_negative_large_boundaries_nan_inf(tmp_path: Path) -> None:
    edge_rows = np.array(
        [
            [0.0, 0.5, 1.0, 1e-5, 1.0 - 1e-5, 0.1234565, 2.5e-6, 3.5e-6],
            [-0.0, -1e-9, -5e-7, -5.00001e-7, -0.5, -1.0, -9.9999994, -9.9999999],
            [9.9999994, 9.999999499999998, 9.9999995, 9.999999500000002, 9.9999999, 10.0, 99.9999999, 100.000001],
            [123456.789012, -987654.321098, 999999999.499999, -999999999.499999, 1e9, -1e9, 1.25e12, -3.75e15],
            [np.nan, -np.nan, np.inf, -np.inf, 1e40, -1e40, 0.3333333, 0.6666667],
        ],
        dtype=np.float64,
    )
    # Prepend pure [0, 1] rows so the chunk starts on the fast9 path and falls back cleanly
    rng = np.random.default_rng(7)
    prefix = rng.random((120, edge_rows.shape[1]), dtype=np.float64)
    mat = np.ascontiguousarray(np.vstack([prefix, edge_rows]))

    out_file = tmp_path / "edges.Q"
    ref_file = tmp_path / "edges_ref.Q"
    tools.save_matrix_f6(mat, str(out_file))
    _assert_matches_savetxt(mat, out_file, ref_file, atol=1e-6)


def test_multi_chunk_large_buffer_crossing(tmp_path: Path) -> None:
    # > 8 MB formatted output (40,000 x 30 x 9B = 10.8 MB) to cross multiple chunks
    rng = np.random.default_rng(2026)
    mat = np.ascontiguousarray(rng.random((40000, 30), dtype=np.float64))
    out_file = tmp_path / "multichunk.P"
    tools.save_matrix_f6(mat, out_file)

    assert out_file.stat().st_size == 40000 * 30 * 9
    loaded = np.loadtxt(out_file, dtype=np.float64)
    assert loaded.shape == mat.shape
    np.testing.assert_allclose(loaded, mat, rtol=0.0, atol=1e-6)


def test_unicode_directory_and_file_paths(tmp_path: Path) -> None:
    uni_dir = tmp_path / "población_日本_αβγ_🧬"
    uni_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(314)
    Q = np.ascontiguousarray(rng.random((33, 5), dtype=np.float64))
    P = np.ascontiguousarray(rng.random((55, 5), dtype=np.float64))

    utils.write_outputs(Q, "corrida_ñ_東京", 5, uni_dir, P=P)
    q_file = uni_dir / "corrida_ñ_東京.5.Q"
    p_file = uni_dir / "corrida_ñ_東京.5.P"
    assert q_file.exists() and p_file.exists()
    _assert_matches_savetxt(Q, q_file, uni_dir / "ref_q.txt")
    _assert_matches_savetxt(P, p_file, uni_dir / "ref_p.txt")


def test_thread_count_determinism_1_vs_4(tmp_path: Path) -> None:
    rng = np.random.default_rng(777)
    mat_fast = np.ascontiguousarray(rng.random((4097, 13), dtype=np.float64))
    mat_var = mat_fast.copy()
    mat_var[0, 0] = -12.345678
    mat_var[1000, 5] = 1e11
    mat_var[2500, 9] = np.nan
    mat_var[4096, 12] = -np.inf

    f1_fast = tmp_path / "t1_fast.Q"
    f4_fast = tmp_path / "t4_fast.Q"
    f1_var = tmp_path / "t1_var.Q"
    f4_var = tmp_path / "t4_var.Q"

    try:
        utils.set_cpu_threads(1)
        tools.save_matrix_f6(mat_fast, f1_fast)
        tools.save_matrix_f6(mat_var, f1_var)

        utils.set_cpu_threads(4)
        tools.save_matrix_f6(mat_fast, f4_fast)
        tools.save_matrix_f6(mat_var, f4_var)
    finally:
        utils.set_cpu_threads(1)

    assert f1_fast.read_bytes() == f4_fast.read_bytes()
    assert f1_var.read_bytes() == f4_var.read_bytes()
    _assert_matches_savetxt(mat_fast, f4_fast, tmp_path / "ref_fast.Q")
    _assert_matches_savetxt(mat_var, f4_var, tmp_path / "ref_var.Q")


def test_io_error_raises_oserror(tmp_path: Path) -> None:
    mat = np.zeros((4, 3), dtype=np.float64)
    missing_parent = tmp_path / "nonexistent_subdir" / "out.Q"
    with pytest.raises(OSError):
        tools.save_matrix_f6(mat, missing_parent)
    with pytest.raises(OSError):
        tools.save_matrix_f6(mat, tmp_path)
