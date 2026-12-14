"""Fused CPU kernels (fast_cpu.h, ADAMIXTURE_CPU_FAST) against the exact float64 paths."""

import numpy as np
import pytest

from adamixture.model import als as als_mod
from adamixture.src import utils
from adamixture.src.utils_c import bvls, em, sqp, tools

fast_available = pytest.mark.skipif(
    not tools.fast_available(), reason="fused CPU kernels need an AVX2 + FMA or ARM64 NEON build"
)

SHAPES = [(1, 1, 2), (37, 19, 3), (133, 61, 5), (70, 300, 9)]


def _problem(M, N, K, seed, missing=True):
    rng = np.random.default_rng(seed)
    G_unp = rng.integers(0, 3, size=(M, N), dtype=np.uint8)
    if missing:
        G_unp[rng.random((M, N)) < 0.05] = 3
        if M >= 5:
            G_unp[2, :] = 3
        if N >= 5:
            G_unp[:, 3] = 3
    P = rng.uniform(0.02, 0.98, size=(M, K))
    P[:, 0] = np.where(rng.random(M) < 0.2, 1.0 - 1e-5, P[:, 0])  # h close to 1
    Q = rng.dirichlet(np.ones(K), size=N)
    return utils.ensure_packed(G_unp, M), G_unp, np.ascontiguousarray(P), np.ascontiguousarray(Q)


@pytest.fixture
def modes():
    """Runs a callable with the original and the fused kernels; restores the switch."""
    mods = (sqp, tools, em)
    prev = [m.fast_enabled() for m in mods]

    def run(fn):
        out = {}
        for fast in (False, True):
            for m in mods:
                m.set_fast(fast)
            out[fast] = fn()
        return out[False], out[True]

    yield run
    for m, p in zip(mods, prev):
        m.set_fast(p)


def test_env_switch_reports_state() -> None:
    for m in (sqp, tools, em):
        prev = m.fast_enabled()
        m.set_fast(False)
        assert not m.fast_enabled()
        m.set_fast(True)
        assert m.fast_enabled() == bool(tools.fast_available())
        m.set_fast(prev)
    prev = bvls.fast_enabled()
    bvls.set_fast(False)
    assert not bvls.fast_enabled()
    bvls.set_fast(True)
    assert bvls.fast_enabled()  # plain C: available on every build
    bvls.set_fast(prev)


@fast_available
@pytest.mark.parametrize("M,N,K", SHAPES)
def test_fused_loglik_matches_exact(modes, M, N, K) -> None:
    G, _, P, Q = _problem(M, N, K, 10 + M + K)
    l0, l1 = modes(lambda: tools.loglikelihood_packed(G.ctypes.data, M, N, P, Q))
    assert l1 == pytest.approx(l0, rel=1e-12, abs=1e-9)


@fast_available
@pytest.mark.parametrize("M,N,K", SHAPES)
def test_fused_sqp_passes_match_exact(modes, M, N, K) -> None:
    G, _, P, Q = _problem(M, N, K, 20 + M + K)

    def run():
        X = np.zeros((N, K, K))
        z = np.zeros((N, K))
        sqp.compute_grad_hess_Q(G, Q, P, X, z, M, N, K, 64)
        Pn = np.empty_like(P)
        sqp.update_p_sqp(G, Q, P, Pn, M, N, K)
        return X, z, Pn

    (X0, z0, P0), (X1, z1, P1) = modes(run)
    # Only the sum-zero (simplex tangent) part of the Q problem is used.
    B = np.linalg.svd(np.ones((1, K)), full_matrices=True)[2][1:].T
    Xt0 = np.einsum("ka,nkl,lb->nab", B, X0, B)
    Xt1 = np.einsum("ka,nkl,lb->nab", B, X1, B)
    scale = np.abs(Xt0).reshape(N, -1).max(1)[:, None, None] + 1e-300
    assert np.abs((Xt1 - Xt0) / scale).max() < 1e-4
    zs = np.abs(z0 @ B).max(1)[:, None] + 1e-300
    assert np.abs((z1 @ B - z0 @ B) / zs).max() < 1e-4
    np.testing.assert_allclose(P1, P0, rtol=0, atol=1e-5)


@fast_available
@pytest.mark.parametrize("M,N,K", SHAPES)
def test_fused_em_steps_match_exact(modes, M, N, K) -> None:
    G, _, P, Q = _problem(M, N, K, 30 + M + K)
    inv_q_bat = np.empty(N)
    em.precompute_inv_q_bat_packed(G, inv_q_bat, M, N)

    def run():
        Pa, Qa, T = P.copy(), Q.copy(), np.empty_like(Q)
        em.em_step_inplace(G, Pa, Qa, T, inv_q_bat, K, M, N)
        P1, Q1 = np.empty_like(P), np.empty_like(Q)
        ll = em.em_targets_with_ll(G, P.copy(), P1, Q, Q1, T, inv_q_bat, K, M, N)
        Pb, Qb = P.copy(), Q.copy()
        mP, vP, mQ, vQ = (np.zeros_like(P), np.zeros_like(P), np.zeros_like(Q), np.zeros_like(Q))
        for t in range(1, 4):
            em.adam_em_step_inplace(G, Pb, Qb, mP, vP, mQ, vQ, T, inv_q_bat,
                                    0.005, 0.8, 0.88, 1e-8, t, K, M, N)
        return Pa, Qa, P1, Q1, ll, Pb, Qb

    r0, r1 = modes(run)
    for a, b in zip(r0[:4], r1[:4]):
        np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-7)
    assert r1[4] == pytest.approx(r0[4], rel=1e-12, abs=1e-9)
    for a, b in zip(r0[5:], r1[5:]):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-4)


@pytest.mark.parametrize("M,N,kp", [(1, 1, 3), (45, 23, 20), (130, 530, 7)])
def test_fused_svd_passes_match_dense(M, N, kp) -> None:
    G, G_unp, _, _ = _problem(M, N, 2, 40 + M)
    rng = np.random.default_rng(M + N)
    f = rng.uniform(0.05, 0.95, M).astype(np.float32)
    w = rng.uniform(0.5, 2.0, M).astype(np.float32)
    X = np.where(G_unp == 3, 0.0, (G_unp.astype(np.float64) - 2.0 * f[:, None]) * w[:, None])
    Xu = np.where(G_unp == 3, 0.0, G_unp.astype(np.float64) - 2.0 * f[:, None])
    O = rng.standard_normal((N, kp)).astype(np.float32)
    Pin = rng.standard_normal((M, kp)).astype(np.float32)

    out = np.empty((M, kp), dtype=np.float32)
    tools.svd_xo(G, M, N, f, w, O, out)
    np.testing.assert_allclose(out, X @ O, rtol=1e-4, atol=1e-4 * np.abs(X @ O).max())
    tools.svd_xo(G, M, N, f, None, O, out)
    np.testing.assert_allclose(out, Xu @ O, rtol=1e-4, atol=1e-4 * np.abs(Xu @ O).max())
    acc = np.empty((N, kp), dtype=np.float32)
    tools.svd_xtp(G, M, N, f, w, Pin, acc)
    np.testing.assert_allclose(acc, X.T @ Pin, rtol=1e-4, atol=1e-4 * np.abs(X.T @ Pin).max())


def test_fused_als_runs_and_is_deterministic() -> None:
    rng = np.random.default_rng(5)
    M, N, K, k = 400, 150, 4, 4
    U = rng.standard_normal((M, k))
    S = np.sort(rng.uniform(1.0, 10.0, k))[::-1]
    V = np.linalg.qr(rng.standard_normal((N, k)))[0]
    f = rng.uniform(0.05, 0.95, M)
    P1, Q1 = als_mod.ALS(U, S, V, f, 3, M, N, K, 50, 1e-9, 0.6)
    P2, Q2 = als_mod.ALS(U, S, V, f, 3, M, N, K, 50, 1e-9, 0.6)
    assert P1.shape == (M, K) and Q1.shape == (N, K)
    np.testing.assert_allclose(Q1.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(P1, P2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(Q1, Q2, rtol=0, atol=1e-12)


def test_als_steps_match_numpy() -> None:
    rng = np.random.default_rng(6)
    M, N, K, L = 300, 90, 3, 4
    Z = rng.standard_normal((M, L))
    Va = rng.standard_normal((N, L))
    w2 = rng.uniform(0.5, 2.0, M)
    Q = rng.dirichlet(np.ones(K), size=N)
    A = np.ascontiguousarray(Q.T @ Q)
    C = np.ascontiguousarray(Va.T @ Q)

    P = np.empty((M, K))
    PtWP, ZtWP = np.empty((K, K)), np.empty((L, K))
    bvls.als_p_step(A, C, Z, w2, P, PtWP, ZtWP, 0.0, 1.0)
    P_ref = np.empty((M, K))
    bvls.batch_bvls_bpp(A, np.ascontiguousarray(Z @ C), P_ref, 0.0, 1.0)
    P_ref = np.clip(P_ref, 1e-5, 1 - 1e-5)
    np.testing.assert_allclose(P, P_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(PtWP, P_ref.T @ (P_ref * w2[:, None]), rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(ZtWP, Z.T @ (P_ref * w2[:, None]), rtol=1e-12, atol=1e-10)

    Qn, Qx = np.empty_like(Q), np.empty_like(Q)
    QtQ, VtQ = np.empty((K, K)), np.empty((L, K))
    rmse = bvls.als_q_step(PtWP, ZtWP, Va, Q, Qn, Qx, 0.5, QtQ, VtQ, 0.0, 1.0)
    Qn_ref = np.empty_like(Q)
    bvls.batch_bvls_bpp(PtWP, np.ascontiguousarray(Va @ ZtWP), Qn_ref, 0.0, 1.0)
    tools.mapQ_d(Qn_ref, N, K)
    Qx_ref = Qn_ref + 0.5 * (Qn_ref - Q)
    tools.mapQ_d(Qx_ref, N, K)
    np.testing.assert_allclose(Qn, Qn_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(Qx, Qx_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(QtQ, Qx_ref.T @ Qx_ref, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(VtQ, Va.T @ Qx_ref, rtol=1e-12, atol=1e-10)
    assert rmse == pytest.approx(np.sqrt(np.mean((Qn_ref - Q) ** 2)), rel=1e-12)


@fast_available
def test_fused_log_array_matches_exact() -> None:
    x = np.concatenate([
        np.exp(np.linspace(-600.0, 600.0, 2048)),
        np.linspace(1e-15, 2.0, 1024),
    ])
    got = tools.log_array(x)
    ref = np.log(x)
    np.testing.assert_allclose(got, ref, rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("K,lower,upper", [(25, 0.0, 1.0), (25, 0.1, 0.85), (40, 0.0, 1.0)])
def test_high_k_bvls_and_nnls_satisfy_kkt(K: int, lower: float, upper: float) -> None:
    rng = np.random.default_rng(100 + K)
    # Near-collinear ancestry covariance to exercise active-set stalls and Murty anti-cycling at K > 20.
    Qm = rng.dirichlet([0.5] * K, K + 5)
    Qm[:, -4:] = Qm[:, :4] + 1e-4 * rng.standard_normal((K + 5, 4))
    A = np.ascontiguousarray(Qm.T @ Qm + 1e-6 * np.eye(K))
    M = 600
    X_true = rng.uniform(-0.5, 1.5, (M, K))
    B = np.ascontiguousarray(X_true @ A + 0.02 * rng.standard_normal((M, K)))

    X_bvls = np.empty((M, K))
    bvls.batch_bvls_bpp(A, B, X_bvls, lower, upper)
    assert np.all(X_bvls >= lower - 1e-8) and np.all(X_bvls <= upper + 1e-8)
    grad_b = X_bvls @ A - B
    at_lo = X_bvls <= lower + 1e-7
    at_hi = X_bvls >= upper - 1e-7
    free_b = ~(at_lo | at_hi)
    assert np.all(grad_b[at_lo] >= -1e-6)
    assert np.all(grad_b[at_hi] <= 1e-6)
    if np.any(free_b):
        assert np.max(np.abs(grad_b[free_b])) < 1e-6

    X_nnls = np.empty((M, K))
    bvls.batch_nnls_bpp(A, B, X_nnls)
    assert np.all(X_nnls >= -1e-8)
    grad_n = X_nnls @ A - B
    at_zero = X_nnls <= 1e-7
    free_n = ~at_zero
    assert np.all(grad_n[at_zero] >= -1e-6)
    if np.any(free_n):
        assert np.max(np.abs(grad_n[free_n])) < 1e-6

    # Exact rank-deficient / singular covariance stays finite and within bounds.
    A_sing = A.copy()
    A_sing[:, -1] = A_sing[:, 0]
    A_sing[-1, :] = A_sing[0, :]
    X_sing = np.empty((M, K))
    bvls.batch_bvls_bpp(A_sing, B, X_sing, lower, upper)
    assert np.isfinite(X_sing).all()
    assert np.all(X_sing >= lower - 1e-8) and np.all(X_sing <= upper + 1e-8)

