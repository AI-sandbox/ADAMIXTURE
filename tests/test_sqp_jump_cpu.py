import numpy as np
import pytest

from adamixture.model import sqp_jump
from adamixture.model.br_qn import optimize_original
from adamixture.src.utils_c import pack_genotypes, tools


def problem(M=400, N=60, K=3, seed=9):
    rng = np.random.default_rng(seed)
    P_true = rng.uniform(.05, .95, (M, K))
    Q_true = rng.dirichlet([.5] * K, N)
    G = rng.binomial(2, P_true @ Q_true.T).astype(np.uint8)
    G[rng.random(G.shape) < .01] = 3
    packed = np.zeros(((M + 3) // 4, N), dtype=np.uint8)
    pack_genotypes(G.ctypes.data, packed.ctypes.data, M, N, packed.shape[0])
    P0 = rng.uniform(.2, .8, (M, K))
    Q0 = rng.dirichlet([1.] * K, N)
    return packed, P0, Q0, M, N, K


def ll_of(G, P, Q, M, N):
    return tools.loglikelihood_packed(G.ctypes.data, M, N, np.ascontiguousarray(P), np.ascontiguousarray(Q))


def test_cpu_sqpjump_matches_brqn_loglikelihood():
    G, P0, Q0, M, N, K = problem()
    p_b, q_b = optimize_original(G, P0.copy(), Q0.copy(), 500, K, M, N, 0.1, 3, 3, verbose=False)
    P, Q = P0.copy(), Q0.copy()
    p_j, q_j = sqp_jump.optimize_jump(G, P, Q, 500, K, M, N, 0.1, 3, verbose=False)
    assert p_j is P and q_j is Q  # result written in place
    ll_b, ll_j = ll_of(G, p_b, q_b, M, N), ll_of(G, p_j, q_j, M, N)
    assert ll_j > ll_of(G, P0, Q0, M, N) + 100.
    assert ll_j >= ll_b - 0.5
    assert np.all((p_j > 0) & (p_j < 1))
    assert np.all(q_j >= 0)
    np.testing.assert_allclose(q_j.sum(1), 1.0, atol=1e-12)


def test_cpu_rejected_jumps_fall_back_to_sqp_sweeps(monkeypatch):
    G, P0, Q0, M, N, K = problem()
    initial = ll_of(G, P0, Q0, M, N)
    # Absurd jump sizes: every candidate lands far away and must be rejected.
    monkeypatch.setattr(sqp_jump, 'jump_coefficients', lambda UtW, n, *a, **k: np.full(n, -50.0))
    trace = []
    p, q = sqp_jump.optimize_jump(G, P0.copy(), Q0.copy(), 6, K, M, N, 0., 10, verbose=False,
                                  scale_tol=False, trace=trace)
    lls = [ll for _, ll in trace]
    assert len(lls) == 6
    assert all(b > a for a, b in zip(lls, lls[1:]))  # every iteration kept the double sweep
    assert ll_of(G, p, q, M, N) > initial + 1.


@pytest.mark.parametrize('depth', [1, 2])
def test_cpu_sqpjump_depths_converge(depth):
    G, P0, Q0, M, N, K = problem(seed=4)
    p, q = sqp_jump.optimize_jump(G, P0.copy(), Q0.copy(), 500, K, M, N, 0.1, 3, depth=depth,
                                  verbose=False)
    p_b, q_b = optimize_original(G, P0.copy(), Q0.copy(), 500, K, M, N, 0.1, 3, 3, verbose=False)
    assert ll_of(G, p, q, M, N) >= ll_of(G, p_b, q_b, M, N) - 0.5
