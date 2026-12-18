import numpy as np
import pytest

torch = pytest.importorskip('torch')

from adamixture.model import br_qn_gpu as brqn  # noqa: E402
from adamixture.model import sqp_mom_gpu as sqpm  # noqa: E402
from adamixture.src import utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402
from adamixture.src.utils_c import pack_genotypes  # noqa: E402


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


@pytest.mark.parametrize('seed', [9, 4])
def test_sqpmom_matches_brqn_loglikelihood(gpu_device, seed):
    G, P, Q, M, N, K = tensors(gpu_device, seed=seed)
    p_b, q_b = brqn.optimize_original_gpu(G, P.clone(), Q.clone(), 500, K, M, N, 0.1, 3, 3,
                                          gpu_device, 64, 128)
    p_m, q_m = sqpm.optimize_mom_gpu(G, P.clone(), Q.clone(), 2000, K, M, N, 0.1, 3,
                                     gpu_device, 64, 128)
    ll_b, ll_m = ll_of(G, p_b, q_b, M), ll_of(G, p_m, q_m, M)
    assert ll_m > ll_of(G, P, Q, M) + 100.
    assert ll_m >= ll_b - 0.5
    assert torch.all((p_m > 0) & (p_m < 1))
    torch.testing.assert_close(q_m.sum(1), torch.ones(N, dtype=q_m.dtype, device=q_m.device))
    assert not torch.equal(P, p_m)  # inputs are not modified


def test_failed_lookahead_restarts_with_plain_sweep(gpu_device, monkeypatch):
    G, P, Q, M, N, K = tensors(gpu_device)
    initial = ll_of(G, P, Q, M)
    monkeypatch.setattr(sqpm, 'next_beta', lambda num, den, beta_max: 50.0)
    trace = []
    p, q = sqpm._optimize_mom_gpu_once(G, P, Q, 6, K, M, N, 0., 10, gpu_device, 64, 128, trace=trace)
    lls = [ll for _, ll in trace]
    assert len(lls) == 6
    assert all(b > a for a, b in zip(lls, lls[1:]))
    assert ll_of(G, p, q, M) > initial + 1.
