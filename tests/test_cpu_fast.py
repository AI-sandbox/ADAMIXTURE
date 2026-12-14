"""Fused CPU kernels (fast_cpu.h) and BVLS solvers against exact float64 references."""

import numpy as np
import pytest

from adamixture.model import als as als_mod
from adamixture.model import em_adam
from adamixture.src import utils
from adamixture.src.utils_c import bvls, em, sqp, tools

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


def _solve_box_qp_ref(H: np.ndarray, g: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Exact float64 Jennrich-Sampson box-QP reference matching sqp.solve_p_box_qp."""
    K = len(p)
    sz = K + 1
    mean_diag = float(np.mean(np.abs(np.diag(H))))

    def sweep_upper(tab: np.ndarray, k: int, inverse: bool) -> None:
        piv = tab[k, k]
        if piv == 0.0:
            return
        inv_p = 1.0 / piv
        tmp = np.empty(sz, dtype=np.float64)
        for i in range(k):
            tmp[i] = tab[i, k]
            tab[i, k] = 0.0
        tmp[k] = 1.0 if inverse else -1.0
        tab[k, k] = 0.0
        for j in range(k + 1, sz):
            tmp[j] = tab[k, j]
            tab[k, j] = 0.0
        for i in range(sz):
            pv = inv_p * tmp[i]
            tab[i, i:sz] -= pv * tmp[i:sz]

    for tr, tau in enumerate((0.0, 1e-6, 1e-4, 1e-2)):
        if tr > 0 and mean_diag <= 0.0:
            break
        tab = np.zeros((sz, sz), dtype=np.float64)
        for k in range(K):
            tab[k, k:K] = H[k, k:K]
            tab[k, k] += tau * mean_diag
            tab[k, K] = g[k]
        d = np.diag(tab).copy()
        ok = True
        for i in range(K):
            if d[i] <= 0.0 or tab[i, i] < d[i] * 1e-8:
                ok = False
                break
            sweep_upper(tab, i, False)
        if not ok:
            continue
        swept = np.ones(K, dtype=bool)
        delta = np.zeros(K, dtype=np.float64)
        for _ in range(1, 1002):
            a = 1.0
            for i in range(K):
                if swept[i]:
                    ui = tab[i, K]
                    if ui > 1e-10:
                        ai = 1.0 - p[i] - delta[i]
                        if ai < a * ui:
                            a = ai / ui
                    elif ui < -1e-10:
                        ai = -p[i] - delta[i]
                        if ai > a * ui:
                            a = ai / ui
            for i in range(K):
                if swept[i]:
                    ui = tab[i, K]
                    delta[i] += a * ui
                    tab[i, K] = (1.0 - a) * ui
            cycled = False
            for i in range(K):
                critical = (0.0 >= p[i] + delta[i] - 1e-5) or (1.0 <= p[i] + delta[i] + 1e-5)
                if swept[i] and abs(tab[i, i]) > 1e-10 and critical:
                    sweep_upper(tab, i, True)
                    swept[i] = False
                    cycled = True
                    break
            if cycled:
                continue
            for i in range(K):
                ui = tab[i, K]
                violation = (ui > 0.0 and 0.0 >= p[i] + delta[i] - 1e-5) or (ui < 0.0 and 1.0 <= p[i] + delta[i] + 1e-5)
                if not swept[i] and violation:
                    sweep_upper(tab, i, False)
                    swept[i] = True
                    cycled = True
                    break
            if cycled:
                continue
            return np.clip(p + delta, 1e-5, 1.0 - 1e-5)
    return np.clip(p, 1e-5, 1.0 - 1e-5)


@pytest.mark.parametrize("M,N,K", SHAPES + [(25, 19, 65)])
def test_fused_loglik_matches_exact(M, N, K) -> None:
    G, G_unp, P, Q = _problem(M, N, K, 10 + M + K)
    l0 = tools.loglikelihood(G_unp, P, Q)
    l1 = tools.loglikelihood_packed(G.ctypes.data, M, N, P, Q)
    assert l1 == pytest.approx(l0, rel=1e-12, abs=1e-9)


@pytest.mark.parametrize("M,N,K", SHAPES)
def test_fused_sqp_passes_match_exact(M, N, K) -> None:
    G, G_unp, P, Q = _problem(M, N, K, 20 + M + K)

    X1 = np.zeros((N, K, K))
    z1 = np.zeros((N, K))
    sqp.compute_grad_hess_Q(G, Q, P, X1, z1, M, N, K, 64)
    P1 = np.empty_like(P)
    sqp.update_p_sqp(G, Q, P, P1, M, N, K)

    # Exact float64 SQP statistics
    m = (G_unp != 3).astype(np.float64)
    g = np.where(G_unp != 3, G_unp, 0).astype(np.float64)
    h = np.clip(P @ Q.T, 1e-10, 1.0 - 1e-10)
    om = np.clip((1.0 - P) @ Q.T, 1e-10, 1.0 - 1e-10)
    ts = m * (g / (h * h) + (2.0 - g) / (om * om))
    tdz = m * (g / h - (2.0 - g) / om)

    # Only the sum-zero (simplex tangent) part of the Q problem is used.
    B = np.linalg.svd(np.ones((1, K)), full_matrices=True)[2][1:].T
    PB = P @ B
    Xt0 = np.einsum("ja,ji,jb->iab", PB, ts, PB)
    zt0 = tdz.T @ PB
    Xt1 = np.einsum("ka,nkl,lb->nab", B, X1, B)
    scale = np.abs(Xt0).reshape(N, -1).max(1)[:, None, None] + 1e-300
    assert np.abs((Xt1 - Xt0) / scale).max() < 1e-4
    zs = np.abs(zt0).max(1)[:, None] + 1e-300
    assert np.abs((z1 @ B - zt0) / zs).max() < 1e-4

    P0 = np.empty_like(P)
    for j in range(M):
        H_j = Q.T @ (ts[j, :, None] * Q)
        g_j = Q.T @ tdz[j]
        P0[j] = _solve_box_qp_ref(H_j, g_j, P[j])
    np.testing.assert_allclose(P1, P0, rtol=0, atol=1e-5)


@pytest.mark.parametrize("M,N,K", SHAPES)
def test_fused_em_steps_match_exact(M, N, K) -> None:
    G, G_unp, P, Q = _problem(M, N, K, 30 + M + K)
    inv_q_bat = np.empty(N)
    em.precompute_inv_q_bat_packed(G, inv_q_bat, M, N)

    # Fused EM / Adam-EM steps
    Pa, Qa, T = P.copy(), Q.copy(), np.empty_like(Q)
    em.em_step_inplace(G, Pa, Qa, T, inv_q_bat, K, M, N)
    P1, Q1 = np.empty_like(P), np.empty_like(Q)
    ll = em.em_targets_with_ll(G, P.copy(), P1, Q, Q1, T, inv_q_bat, K, M, N)
    Pb, Qb = P.copy(), Q.copy()
    mP, vP, mQ, vQ = (np.zeros_like(P), np.zeros_like(P), np.zeros_like(Q), np.zeros_like(Q))
    for t in range(1, 4):
        em.adam_em_step_inplace(G, Pb, Qb, mP, vP, mQ, vQ, T, inv_q_bat,
                                0.005, 0.8, 0.88, 1e-8, t, K, M, N)

    # Exact float64 reference via P_step / Q_step (count_q_bat=True) + loglikelihood
    Pa0, Qa0 = P.copy(), Q.copy()
    T0, P_tmp, Q_tmp, q_bat = np.zeros_like(Q), np.empty_like(P), np.empty_like(Q), np.zeros(N)
    em_adam.emStep(G, Pa0, Qa0, T0, P_tmp, Q_tmp, q_bat, K, M, N)
    ll0 = tools.loglikelihood(G_unp, P, Q)
    Pb0, Qb0 = P.copy(), Q.copy()
    mP0, vP0, mQ0, vQ0 = (np.zeros_like(P), np.zeros_like(P), np.zeros_like(Q), np.zeros_like(Q))
    t_list = [0]
    for _ in range(3):
        em_adam.adamStep(G, Pb0, Qb0, T0, P_tmp, Q_tmp, q_bat, K, M, N,
                         mP0, vP0, mQ0, vQ0, t_list, 0.005, 0.8, 0.88, 1e-8)

    for a, b in ((Pa0, Pa), (Qa0, Qa), (Pa0, P1), (Qa0, Q1)):
        np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-7)
    assert ll == pytest.approx(ll0, rel=1e-12, abs=1e-9)
    np.testing.assert_allclose(Pb, Pb0, rtol=0, atol=1e-4)
    np.testing.assert_allclose(Qb, Qb0, rtol=0, atol=1e-4)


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
