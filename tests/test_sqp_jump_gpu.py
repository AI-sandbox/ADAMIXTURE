import numpy as np
import pytest

from adamixture.entry import parse_args

torch = pytest.importorskip('torch')

from adamixture.model import br_qn_gpu as brqn  # noqa: E402
from adamixture.model import sqp_jump_gpu as sqpj  # noqa: E402
from adamixture.src import utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402
from adamixture.src.utils_c import pack_genotypes  # noqa: E402


def gram(U, V, depth):
    """U' [U | V] laid out as the solver's ring buffer (U block, then V block at `depth`)."""
    n = U.shape[1]
    W = np.zeros((U.shape[0], 2 * depth))
    W[:, :n] = U
    W[:, depth:depth + n] = V
    return U.T @ W


def linear_run(J, x_star, x0, iters):
    xs = [x0]
    for _ in range(iters):
        xs.append(x_star + J @ (xs[-1] - x_star))
    return xs


def test_depth1_tail_is_geometric_sum():
    rho = 0.8
    u = np.array([1.0, 2.0, -1.0])
    v = rho * u
    t = sqpj.jump_coefficients(gram(u[:, None], v[:, None], 1), 1, 1, 0, rho_max=0.99)
    np.testing.assert_allclose(t, [rho / (1 - rho)])


@pytest.mark.parametrize('rho, expected', [(1.5, 0.9 / (1 - 0.9)), (-0.5, -0.5 / 1.5), (-3.0, -0.9 / 1.9)])
def test_depth1_contraction_rate_is_clipped(rho, expected):
    u = np.array([1.0, -2.0])
    v = rho * u
    t = sqpj.jump_coefficients(gram(u[:, None], v[:, None], 1), 1, 1, 0, rho_max=0.9)
    np.testing.assert_allclose(t, [expected], atol=1e-12)


def test_multi_mode_jump_reaches_linear_fixed_point():
    rng = np.random.default_rng(0)
    B = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    J = B @ np.diag([0.95, 0.7, 0.0, 0.0]) @ B.T  # two slow modes, two converged ones
    x_star = rng.normal(size=4)
    x0 = x_star + B[:, :2] @ np.array([1.0, -0.5])
    xs = linear_run(J, x_star, x0, 4)
    # pairs (x1 - x0, x2 - x1) and (x3 - x2, x4 - x3), as two solver iterations
    U = np.stack([xs[1] - xs[0], xs[3] - xs[2]], 1)
    V = np.stack([xs[2] - xs[1], xs[4] - xs[3]], 1)
    t = sqpj.jump_coefficients(gram(U, V, 3), 2, 3, 1, rho_max=0.999)
    np.testing.assert_allclose(xs[4] + V @ t, x_star, atol=1e-8)


def test_degenerate_history_gives_no_jump():
    U = np.zeros((5, 1))
    t = sqpj.jump_coefficients(gram(U, U, 1), 1, 1, 0, rho_max=0.99)
    assert np.all(t == 0.0)


def test_cli_accepts_sqpjump():
    args = parse_args(['-k', '2', '--algorithm', 'sqpjump', '--save_dir', 'out',
                       '--data_path', 'data.bed', '--name', 't'])
    assert args.algorithm == 'sqpjump'


@pytest.fixture(params=['mps', 'cuda'])
def gpu_device(request):
    name = request.param
    if name == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    if name == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    device = torch.device(name)
    utils.load_extensions(Device(name))
    return device


def tensors(device, M=400, N=60, K=3, seed=9):
    rng = np.random.default_rng(seed)
    P_true = rng.uniform(.05, .95, (M, K))
    Q_true = rng.dirichlet([.5] * K, N)
    G = rng.binomial(2, P_true @ Q_true.T).astype(np.uint8)
    G[rng.random(G.shape) < .01] = 3
    packed = np.zeros(((M + 3) // 4, N), dtype=np.uint8)
    pack_genotypes(G.ctypes.data, packed.ctypes.data, M, N, packed.shape[0])
    dtype = utils.get_dtype(device)
    P0 = rng.uniform(.2, .8, (M, K))
    Q0 = rng.dirichlet([1.] * K, N)
    Gt = torch.from_numpy(packed).to(device)
    return (Gt, torch.tensor(P0, dtype=dtype, device=device),
            torch.tensor(Q0, dtype=dtype, device=device), M, N, K)


def ll_of(G, P, Q, M):
    return utils.loglikelihood_cpu_chunked(G.cpu(), P.cpu().double(), Q.cpu().double(), M, 64)


def test_sqpjump_matches_brqn_loglikelihood(gpu_device):
    G, P, Q, M, N, K = tensors(gpu_device)
    p_b, q_b = brqn.optimize_original_gpu(G, P.clone(), Q.clone(), 500, K, M, N, 0.1, 3, 3,
                                          gpu_device, 64, 128)
    p_j, q_j = sqpj.optimize_jump_gpu(G, P.clone(), Q.clone(), 500, K, M, N, 0.1, 3,
                                      gpu_device, 64, 128)
    ll_b, ll_j = ll_of(G, p_b, q_b, M), ll_of(G, p_j, q_j, M)
    assert ll_j > ll_of(G, P, Q, M) + 100.
    assert ll_j >= ll_b - 0.5
    # feasibility
    assert torch.all((p_j > 0) & (p_j < 1))
    torch.testing.assert_close(q_j.sum(1), torch.ones(N, dtype=q_j.dtype, device=q_j.device))
    # inputs are not modified
    assert not torch.equal(P, p_j)


def test_rejected_jumps_fall_back_to_sqp_sweeps(gpu_device, monkeypatch):
    G, P, Q, M, N, K = tensors(gpu_device)
    initial = ll_of(G, P, Q, M)
    p0, q0 = P.clone(), Q.clone()

    def poor_candidate(p, q, **kwargs):
        p.copy_(p0)
        q.copy_(q0)

    monkeypatch.setattr(sqpj, '_mapPQ_gpu', poor_candidate)
    trace = []
    p, q = sqpj._optimize_jump_gpu_once(G, P, Q, 5, K, M, N, 0., 1, 10, gpu_device, 64, 128,
                                        trace=trace)
    lls = [ll for _, ll in trace]
    assert all(b > a for a, b in zip(lls, lls[1:]))  # every iteration kept the double sweep
    assert ll_of(G, p, q, M) > initial + 1.
