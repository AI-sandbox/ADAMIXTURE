"""Fused CUDA randomized-SVD passes (svd_xv, svd_xtu) vs. float64 references.

Covers every padded rank bucket, odd N and M (tile padding, partial byte rows), missing
genotypes, the optional per-SNP scale, host-side chunking (m_start > 0) and the
split-individual grid of svd_xv (few SNP blocks -> atomic accumulation).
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


def make(M, N, seed):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 3, (M, N)).astype(np.uint8)
    g[rng.random((M, N)) < 0.05] = 3
    packed = np.zeros(((M + 3) // 4, N), dtype=np.uint8)
    pack_genotypes(g.ctypes.data, packed.ctypes.data, M, N, packed.shape[0])
    f = rng.uniform(0.05, 0.95, M).astype(np.float32)
    return g, packed, f


def centred(g, f):
    return np.where(g != 3, g - 2.0 * f.astype(np.float64)[:, None], 0.0)


def rel_err(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


# Targeted cases covering every rank bucket (20..64) + generic L > 64, scaled/unscaled,
# host-side chunking (m_start > 0), split-individual atomic grids (small M) and full-GPU grids.
SVD_CASES = [
    (1001, 777, 20, False, 0),
    (1001, 777, 23, True, 0),
    (1001, 777, 32, False, 0),
    (1001, 777, 48, True, 0),
    (1001, 777, 64, False, 0),
    (1001, 777, 68, False, 0),
    (1001, 777, 74, True, 0),
    (1001, 777, 23, True, 256),
    (1001, 777, 64, False, 256),
    (1001, 777, 74, True, 256),
    (130, 5003, 24, True, 0),
    (130, 5003, 74, False, 0),
    (60001, 301, 24, False, 0),
]


@pytest.mark.parametrize('M,N,L,scaled,chunk', SVD_CASES)
def test_svd_passes_match_reference(dev, M, N, L, scaled, chunk):
    g, packed, f = make(M, N, seed=M + N + L)
    rng = np.random.default_rng(L)
    V = rng.standard_normal((N, L)).astype(np.float32)
    U = rng.standard_normal((M, L)).astype(np.float32)
    sc = rng.uniform(0.5, 2.0, M).astype(np.float32) if scaled else None
    X = centred(g, f)
    s = sc.astype(np.float64) if scaled else np.ones(M)
    xv_ref = s[:, None] * (X @ V.astype(np.float64))
    xtu_ref = X.T @ (s[:, None] * U.astype(np.float64))

    Gt = torch.from_numpy(packed)
    Gt = Gt.to(dev) if chunk == 0 else Gt  # a host-resident G is streamed in chunks
    ft = torch.tensor(f, device=dev)
    st = torch.tensor(sc, device=dev) if scaled else None
    chunk_size = chunk if chunk else 8192
    xv = fused_gpu.svd_xv(Gt, ft, st, torch.tensor(V, device=dev), M, chunk_size)
    xtu = fused_gpu.svd_xtu(Gt, ft, st, torch.tensor(U, device=dev), M, N, chunk_size)
    assert xv.shape == (M, L) and xtu.shape == (N, L)
    assert rel_err(xv.double().cpu().numpy(), xv_ref) < 1e-5
    assert rel_err(xtu.double().cpu().numpy(), xtu_ref) < 1e-5
