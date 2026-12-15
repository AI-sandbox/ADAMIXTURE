"""Fused CUDA SNP passes (P-side gradient/Hessian, Adam-EM A/B) vs. float64 references.

Covers shapes that exercise tile padding (N not a multiple of 4 or of the 256-individual
tile), partial byte rows (M not a multiple of 4), missing genotypes, host-side chunking
(m_start > 0) and the split-individual grid (few SNP blocks -> atomic accumulation).
"""
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from adamixture.model import fused_gpu  # noqa: E402
from adamixture.src import utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402
from adamixture.src.utils_c import pack_genotypes  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')


@pytest.fixture(scope='module')
def dev():
    utils.load_extensions(Device('cuda'))
    if not utils._FUSED_AVAILABLE:
        pytest.skip('fused CUDA kernels unavailable')
    return torch.device('cuda')


def make(M, N, K, seed):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 3, (M, N)).astype(np.uint8)
    g[rng.random((M, N)) < 0.05] = 3
    packed = np.zeros(((M + 3) // 4, N), dtype=np.uint8)
    pack_genotypes(g.ctypes.data, packed.ctypes.data, M, N, packed.shape[0])
    P = rng.uniform(1e-3, 1 - 1e-3, (M, K))
    Q = rng.dirichlet([0.7] * K, N)
    return g, packed, P, Q


def reference_p(g, P, Q):
    obs = g != 3
    gf = np.where(obs, g, 0).astype(np.float64)
    g2 = np.where(obs, 2.0 - g, 0.0)
    h = np.maximum(P @ Q.T, 1e-10)
    omh = np.maximum((1 - P) @ Q.T, 1e-10)
    ca, cb = gf / h, g2 / omh
    Xtz = (ca - cb) @ Q
    W = ca / h + cb / omh
    XtX = np.stack([(W * Q[:, k]) @ Q for k in range(Q.shape[1])], axis=1)
    return XtX, Xtz


def reference_q(g, P, Q):
    obs = g != 3
    gf = np.where(obs, g, 0).astype(np.float64)
    g2 = np.where(obs, 2.0 - g, 0.0)
    h = np.maximum(P @ Q.T, 1e-10)
    omh = np.maximum((1 - P) @ Q.T, 1e-10)
    ca, cb = gf / h, g2 / omh
    Xtz = ca.T @ P + cb.T @ (1.0 - P)
    w1, w2 = ca / h, cb / omh
    K = P.shape[1]
    O = 1.0 - P
    XtX = np.stack([(w1.T * P[:, k]) @ P + (w2.T * O[:, k]) @ O for k in range(K)], axis=1)
    return XtX, Xtz


def reference_loglik(g, P, Q):
    obs = g != 3
    gf = np.where(obs, g, 0).astype(np.float64)
    g2 = np.where(obs, 2.0 - g, 0.0)
    h = np.maximum(P @ Q.T, 1e-10)
    omh = np.maximum((1 - P) @ Q.T, 1e-10)
    return float(np.sum(gf * np.log(h) + g2 * np.log(omh)))


def reference_ab(g, P, Q):
    obs = g != 3
    gf = np.where(obs, g, 0).astype(np.float64)
    g2 = np.where(obs, 2.0 - g, 0.0)
    lo, hi = 1e-5, 1 - 1e-5
    h = np.clip(P @ Q.T, lo, hi)
    omh = np.clip((1 - P) @ Q.T, lo, hi)
    ca, cb = gf / h, g2 / omh
    return ca @ Q, cb @ Q, ca.T @ P + cb.T @ (1.0 - P), obs.sum(axis=0).astype(np.float64)


def rel_err(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


# Targeted cases covering odd M/N (tile padding, partial byte rows), missing genotypes,
# host-side chunking (m_start > 0), split-individual grids (atomic accumulation for small M),
# full-GPU single-pass grids (large M), and both sides of each pass's specialized-K limit
# (fused_kernel.cu FK_MAX_K_*: Q grad/Hess 20, P grad/Hess 19, log-likelihood and EM 32).
P_CASES = [
    (1001, 777, 1, 0),
    (1001, 777, 5, 0),
    (1001, 777, 8, 0),
    (1001, 777, 16, 0),
    (1001, 777, 17, 0),
    (1001, 777, 19, 0),
    (1001, 777, 20, 0),
    (1001, 777, 35, 0),
    (1001, 777, 64, 0),
    (1001, 777, 5, 256),
    (1001, 777, 19, 256),
    (1001, 777, 16, 256),
    (1001, 777, 35, 256),
    (130, 5003, 5, 0),
    (130, 5003, 35, 0),
    (60001, 301, 5, 0),
]

Q_CASES = [
    (1001, 777, 8, 0),
    (1001, 777, 17, 0),
    (1001, 777, 20, 0),
    (1001, 777, 20, 256),
    (1001, 777, 21, 0),
    (1001, 777, 32, 0),
    (1001, 777, 33, 0),
    (1001, 777, 35, 0),
    (1001, 777, 64, 0),
    (1001, 777, 35, 256),
    (130, 5003, 35, 0),
]

EM_CASES = [
    (1001, 777, 1),
    (1001, 777, 8),
    (1001, 777, 16),
    (1001, 777, 17),
    (1001, 777, 24),
    (1001, 777, 32),
    (1001, 777, 33),
    (1001, 777, 35),
    (1001, 777, 64),
    (130, 5003, 35),
]


@pytest.mark.parametrize('M,N,K,chunk', P_CASES)
def test_p_grad_hess_matches_reference(dev, M, N, K, chunk):
    g, packed, P, Q = make(M, N, K, seed=M + N + K)
    XtX_ref, Xtz_ref = reference_p(g, P, Q.astype(np.float32).astype(np.float64))
    Gt = torch.from_numpy(packed)
    Gt = Gt.to(dev) if chunk == 0 else Gt  # a host-resident G is streamed in chunks
    Pt, Qt = torch.tensor(P, device=dev), torch.tensor(Q, device=dev)
    XtX = torch.full((M, K, K), 7.0, dtype=torch.float64, device=dev)
    Xtz = torch.full((M, K), 7.0, dtype=torch.float64, device=dev)
    fused_gpu.p_grad_hess(Gt, Pt, Qt, M, XtX, Xtz, chunk or M)
    assert rel_err(XtX.cpu().numpy(), XtX_ref) < 2e-5
    assert rel_err(Xtz.cpu().numpy(), Xtz_ref) < 2e-5


@pytest.mark.parametrize('M,N,K,chunk', Q_CASES)
def test_q_grad_hess_matches_reference(dev, M, N, K, chunk):
    g, packed, P, Q = make(M, N, K, seed=2 * M + N + K)
    XtX_ref, Xtz_ref = reference_q(g, P, Q.astype(np.float32).astype(np.float64))
    Gt = torch.from_numpy(packed)
    Gt = Gt.to(dev) if chunk == 0 else Gt
    Pt, Qt = torch.tensor(P, device=dev), torch.tensor(Q, device=dev)
    XtX = torch.full((N, K, K), 7.0, dtype=torch.float64, device=dev)
    Xtz = torch.full((N, K), 7.0, dtype=torch.float64, device=dev)
    fused_gpu.q_grad_hess(Gt, Pt, Qt, M, XtX, Xtz, chunk or M)
    assert rel_err(XtX.cpu().numpy(), XtX_ref) < 2e-5
    assert rel_err(Xtz.cpu().numpy(), Xtz_ref) < 2e-5


@pytest.mark.parametrize('side', ['p', 'q'])
def test_generic_grad_hess_ignores_global_tf32(dev, side):
    # The generic grad/Hess path (K above FK_MAX_K_Q / FK_MAX_K_P) runs float32 cuBLAS GEMMs; a caller enabling TF32 globally must not
    # degrade them, and the caller's setting must be restored afterwards.
    M, N, K = 1001, 777, 35
    g, packed, P, Q = make(M, N, K, seed=11 + K)
    Qr = Q.astype(np.float32).astype(np.float64)
    XtX_ref, Xtz_ref = (reference_p if side == 'p' else reference_q)(g, P, Qr)
    rows = M if side == 'p' else N
    Gt = torch.from_numpy(packed).to(dev)
    Pt, Qt = torch.tensor(P, device=dev), torch.tensor(Q, device=dev)
    XtX = torch.zeros((rows, K, K), dtype=torch.float64, device=dev)
    Xtz = torch.zeros((rows, K), dtype=torch.float64, device=dev)
    fn = fused_gpu.p_grad_hess if side == 'p' else fused_gpu.q_grad_hess
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        fn(Gt, Pt, Qt, M, XtX, Xtz, M)
        assert torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    assert rel_err(XtX.cpu().numpy(), XtX_ref) < 2e-5
    assert rel_err(Xtz.cpu().numpy(), Xtz_ref) < 2e-5


@pytest.mark.parametrize('M,N,K,chunk', Q_CASES)
def test_loglik_matches_reference(dev, M, N, K, chunk):
    g, packed, P, Q = make(M, N, K, seed=5 * M + N + K)
    ll_ref = reference_loglik(g, P, Q)
    Gt = torch.from_numpy(packed)
    Gt = Gt.to(dev) if chunk == 0 else Gt
    Pt, Qt = torch.tensor(P, device=dev), torch.tensor(Q, device=dev)
    ll = fused_gpu.loglik(Gt, Pt, Qt, M, chunk or M)
    assert abs(ll - ll_ref) / abs(ll_ref) < 1e-6


@pytest.mark.parametrize('M,N,K', EM_CASES)
def test_em_ab_matches_reference(dev, M, N, K):
    g, packed, P, Q = make(M, N, K, seed=3 * M + N + K)
    A_ref, B_ref, T_ref, cnt_ref = reference_ab(g, P, Q.astype(np.float32).astype(np.float64))
    Pt, Qt = torch.tensor(P, device=dev), torch.tensor(Q, device=dev)
    A = torch.full((M, K), 7.0, dtype=torch.float64, device=dev)
    B = torch.full((M, K), 7.0, dtype=torch.float64, device=dev)
    T = torch.empty((N, K), dtype=torch.float64, device=dev)
    cnt = torch.empty((N,), dtype=torch.float64, device=dev)
    fused_gpu.em_stats(torch.from_numpy(packed).to(dev), Pt, Qt, M, A, B, T, M, counts=cnt)
    assert rel_err(A.cpu().numpy(), A_ref) < 2e-5
    assert rel_err(B.cpu().numpy(), B_ref) < 2e-5
    assert rel_err(T.cpu().numpy(), T_ref) < 2e-5
    assert np.array_equal(cnt.cpu().numpy(), cnt_ref)
