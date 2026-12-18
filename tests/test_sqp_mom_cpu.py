import numpy as np
import pytest

from adamixture.entry import parse_args
from adamixture.model import sqp_mom
from adamixture.model.br_qn import optimize_original
from adamixture.model.sqp_momentum import next_beta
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


@pytest.mark.parametrize('num, den, expected', [
    (0.8, 1.0, 0.8),     # aligned steps shrinking by 0.8: follow the slow direction
    (2.0, 1.0, 0.95),    # clipped at beta_max
    (-0.3, 1.0, 0.0),    # oscillating steps: no momentum
    (1.0, 0.0, 0.0),     # zero previous step
])
def test_next_beta(num, den, expected):
    assert next_beta(num, den, 0.95) == pytest.approx(expected)


def test_cli_accepts_sqpmom():
    args = parse_args(['-k', '2', '--algorithm', 'sqpmom', '--save_dir', 'out',
                       '--data_path', 'data.bed', '--name', 't'])
    assert args.algorithm == 'sqpmom'


@pytest.mark.parametrize('seed', [9, 4])
def test_cpu_sqpmom_matches_brqn_loglikelihood(seed):
    G, P0, Q0, M, N, K = problem(seed=seed)
    p_b, q_b = optimize_original(G, P0.copy(), Q0.copy(), 500, K, M, N, 0.1, 3, 3, verbose=False)
    P, Q = P0.copy(), Q0.copy()
    p_m, q_m = sqp_mom.optimize_mom(G, P, Q, 2000, K, M, N, 0.1, 3, verbose=False)
    assert p_m is P and q_m is Q  # result written in place
    ll_b, ll_m = ll_of(G, p_b, q_b, M, N), ll_of(G, p_m, q_m, M, N)
    assert ll_m > ll_of(G, P0, Q0, M, N) + 100.
    assert ll_m >= ll_b - 0.5
    assert np.all((p_m > 0) & (p_m < 1))
    assert np.all(q_m >= 0)
    np.testing.assert_allclose(q_m.sum(1), 1.0, atol=1e-12)


def test_cpu_failed_lookahead_restarts_with_plain_sweep(monkeypatch):
    G, P0, Q0, M, N, K = problem()
    initial = ll_of(G, P0, Q0, M, N)
    # Absurd momentum: every look-ahead lands far away, loses, and must fall back to the plain
    # sweep from the current point, so the log-likelihood still rises every iteration.
    monkeypatch.setattr(sqp_mom, 'next_beta', lambda num, den, beta_max: 50.0)
    trace = []
    p, q = sqp_mom.optimize_mom(G, P0.copy(), Q0.copy(), 6, K, M, N, 0., 10, verbose=False, trace=trace)
    lls = [ll for _, ll in trace]
    assert len(lls) == 6
    assert all(b > a for a, b in zip(lls, lls[1:]))
    assert ll_of(G, p, q, M, N) > initial + 1.
