"""Projection must leave missing genotypes out of the fit.

A missing genotype (code 3) carries no information: each sample must be fitted
on the SNPs it has, exactly as if the missing SNPs were absent from both G and P.
"""

import numpy as np
import pytest

from adamixture.src.projection import optimize_projection_cpu
from adamixture.src.utils_c import batch_bvls_bpp, batch_bvls_bpp_per_sample

K = 3
N = 60
M = 1500
CHUNK = 256


def _simulate(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    p = np.clip(rng.beta(0.5, 0.5, size=(M, K)), 0.02, 0.98)
    Q = rng.dirichlet(np.ones(K), size=N)
    G = rng.binomial(2, p @ Q.T).astype(np.uint8)
    return G, p, Q


def _project(G: np.ndarray, P: np.ndarray, **kw) -> np.ndarray:
    return optimize_projection_cpu(G, P, chunk_size=CHUNK, K=P.shape[1], M=P.shape[0], N=G.shape[1], **kw)


@pytest.mark.parametrize("seed", [1, 2])
def test_each_sample_is_fitted_on_its_observed_snps_only(seed: int) -> None:
    G, p, _ = _simulate(seed)
    rng = np.random.default_rng(100 + seed)
    G_miss = G.copy()
    G_miss[rng.random(G.shape) < rng.uniform(0.0, 0.4, size=N)] = 3  # per-sample missing rates

    Q = _project(G_miss, p, align_orientation=False)
    for n in range(N):
        obs = G_miss[:, n] != 3
        Q_n = optimize_projection_cpu(G[obs, n:n + 1], p[obs], chunk_size=CHUNK, K=K, M=int(obs.sum()), N=1,
                                      align_orientation=False)
        np.testing.assert_allclose(Q[n], Q_n[0], atol=1e-6)


def test_snps_missing_in_all_samples_equal_dropping_them() -> None:
    G, p, _ = _simulate(3)
    drop = np.random.default_rng(3).choice(M, M // 3, replace=False)
    keep = np.setdiff1d(np.arange(M), drop)
    G_miss = G.copy()
    G_miss[drop] = 3
    np.testing.assert_allclose(_project(G_miss, p), _project(G[keep], p[keep]), atol=1e-6)


def test_missing_on_population_specific_snps_does_not_bias_q() -> None:
    G, p, _ = _simulate(4)
    # The SNPs where population 0's allele is most frequent relative to the others.
    specific = np.argsort(p[:, 0] - p[:, 1:].mean(axis=1))[-M // 10:]
    G_miss = G.copy()
    G_miss[specific] = 3
    Q_full = _project(G, p)
    Q_miss = _project(G_miss, p)
    # Losing 10% of SNPs costs precision, not a systematic shift away from population 0.
    assert abs(np.mean(Q_miss[:, 0] - Q_full[:, 0])) < 0.01
    assert np.max(np.abs(Q_miss - Q_full)) < 0.1


def test_orientation_is_still_detected_with_missing_genotypes() -> None:
    G, p, Q_true = _simulate(5)
    mask = np.random.default_rng(5).random(G.shape) < 0.2
    G_miss = G.copy()
    G_miss[mask] = 3
    G_comp = (2 - G).astype(np.uint8)
    G_comp[mask] = 3
    # The same genotypes give the same answer whichever way P is written.
    np.testing.assert_allclose(_project(G_miss, 1.0 - p), _project(G_miss, p), atol=1e-6)
    # Complemented genotypes are recognised, so accuracy matches the original encoding.
    err_same = np.mean(np.abs(_project(G_miss, p) - Q_true))
    err_comp = np.mean(np.abs(_project(G_comp, p) - Q_true))
    assert err_comp < 0.03 and err_same < 0.03


def test_samples_with_fewer_observed_genotypes_than_k_get_uniform_q() -> None:
    G, p, _ = _simulate(6)
    G_miss = G.copy()
    G_miss[::7, 3:] = 3
    G_miss[:, 0] = 3                  # nothing observed
    G_miss[K - 1:, 1] = 3             # K - 1 observed: undetermined
    G_miss[K:, 2] = 3                 # K observed: fitted
    Q = _project(G_miss, p)
    np.testing.assert_allclose(Q[:2], np.full((2, K), 1.0 / K))
    assert not np.allclose(Q[2], 1.0 / K)
    np.testing.assert_allclose(Q[2:], _project(G_miss[:, 2:], p), atol=1e-6)


def test_no_missing_path_is_unchanged() -> None:
    G, p, _ = _simulate(7)
    G2 = G.copy()
    G2[0, 0] = 3  # forces the per-sample path; with one missing entry the rest must agree
    Q, Q2 = _project(G, p), _project(G2, p)
    np.testing.assert_allclose(Q[1:], Q2[1:], atol=1e-6)


@pytest.mark.parametrize("block", [7, 25])
def test_result_does_not_depend_on_the_sample_block_size(monkeypatch: pytest.MonkeyPatch, block: int) -> None:
    from adamixture.src import projection

    G, p, _ = _simulate(11)
    G_miss = G.copy()
    G_miss[np.random.default_rng(11).random(G.shape) < 0.2] = 3
    G_miss[:, 30] = 3  # a sample with nothing observed, inside a later block
    G_comp = (2 - G_miss).astype(np.uint8)
    G_comp[G_miss == 3] = 3
    one_block = [_project(g, p) for g in (G_miss, G_comp)]
    monkeypatch.setattr(projection, "_MISSING_BLOCK_MAX", block)  # 7: several blocks, the last one partial
    for g, Q_ref in zip((G_miss, G_comp), one_block, strict=True):
        np.testing.assert_allclose(_project(g, p), Q_ref, atol=1e-12)


def test_per_sample_bvls_matches_shared_bvls_for_identical_matrices() -> None:
    rng = np.random.default_rng(8)
    X = rng.random((200, K))
    A = np.ascontiguousarray(X.T @ X)
    B = np.ascontiguousarray(rng.random((50, K)) * 20)
    out_shared = np.empty((50, K))
    batch_bvls_bpp(A, B, out_shared, 0.0, 1.0)
    A_stack = np.ascontiguousarray(np.broadcast_to(A, (50, K, K)))
    X0 = np.ascontiguousarray(B @ np.linalg.pinv(A).T)
    out_per = np.empty((50, K))
    batch_bvls_bpp_per_sample(A_stack, B, X0, out_per, 0.0, 1.0)
    np.testing.assert_allclose(out_per, out_shared, atol=1e-10)


def test_projection_gpu_matches_cpu_with_missing_genotypes() -> None:
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        pytest.skip("Neither CUDA nor MPS is available")

    from adamixture.src import utils
    from adamixture.src.projection import optimize_projection_gpu

    utils.load_extensions(device)
    G, p, _ = _simulate(9)
    specific = np.argsort(p[:, 0] - p[:, 1:].mean(axis=1))[-M // 10:]
    G_miss = G.copy()
    G_miss[specific] = 3
    G_miss[np.random.default_rng(9).random(G.shape) < 0.1] = 3
    G_t = torch.from_numpy(utils.ensure_packed(G_miss, M)).to(device)
    P_t = torch.tensor(p, dtype=utils.get_dtype(device), device=device)
    Q_gpu = optimize_projection_gpu(G_t, P_t, chunk_size=CHUNK, K=K, M=M, N=N, device=device).cpu().numpy()
    np.testing.assert_allclose(Q_gpu, _project(G_miss, p), atol=1e-4)


@pytest.mark.parametrize("M, N, rate", [(37, 5, 0.0), (37, 5, 1.0), (9001, 70, 0.003), (9001, 70, 0.3), (20003, 130, 0.05)])
def test_missing_stats_kernel_matches_brute_force(M: int, N: int, rate: float) -> None:
    from adamixture.src import utils
    from adamixture.src.utils_c import tools

    rng = np.random.default_rng(M + N)
    K = 4
    P = rng.random((M, K))
    G = rng.integers(0, 3, size=(M, N)).astype(np.uint8)
    G[rng.random((M, N)) < rate] = 3
    G[:, 1] = 3  # one sample with nothing observed
    Gp = utils.ensure_packed(G, M)
    for n0, n1 in ((0, N), (1, N - 1)):
        nb = n1 - n0
        A = np.empty((nb, K, K))
        u = np.empty((nb, K))
        c = np.empty(nb)
        tools.projection_missing_stats(Gp, P, M, n0, n1, A, u, c)
        miss = (G[:, n0:n1] == 3).astype(np.float64)
        np.testing.assert_allclose(c, miss.sum(axis=0))
        np.testing.assert_allclose(u, miss.T @ P, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(A, np.einsum("jn,ja,jb->nab", miss, P, P), rtol=1e-12, atol=1e-9)


def test_cholesky_solve_matches_numpy_and_flags_singular_matrices() -> None:
    from adamixture.src.utils_c import batch_cholesky_solve

    rng = np.random.default_rng(10)
    X = rng.random((40, 30, K))
    A = np.ascontiguousarray(np.einsum("nja,njb->nab", X, X))
    A[3] = np.outer(X[3, 0], X[3, 0])  # rank 1
    A[7] = 0.0
    B = np.ascontiguousarray(rng.random((40, K)))
    out = np.empty((40, K))
    failed = np.zeros(40, dtype=np.uint8)
    batch_cholesky_solve(A, B, out, failed)
    assert failed.tolist() == [1 if i in (3, 7) else 0 for i in range(40)]
    ok = failed == 0
    np.testing.assert_allclose(out[ok], np.linalg.solve(A[ok], B[ok][..., None])[..., 0], rtol=1e-9)
