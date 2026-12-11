"""CUDA batched BVLS (block principal pivoting): min 0.5 x'Ax - b'x s.t. lo <= x <= hi
per row, with one shared positive-definite A. Checked through the KKT conditions and,
with inactive bounds, against a dense solve."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from adamixture.src import utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')


@pytest.fixture(scope='module')
def bvls():
    utils.load_extensions(Device('cuda'))
    return torch.ops.bvls_kernel.batch_bvls_bpp_cuda


def problem(M, K, seed, spread=1.0):
    rng = np.random.default_rng(seed)
    Qm = rng.dirichlet([0.7] * K, 4 * K + 20)
    A = Qm.T @ Qm + 1e-3 * np.eye(K)
    X_true = rng.normal(0.5, spread, (M, K))
    B = X_true @ A.T + 0.01 * rng.normal(size=(M, K))
    dev = torch.device('cuda')
    return torch.tensor(A, device=dev), torch.tensor(B, device=dev)


@pytest.mark.parametrize('K', [1, 5, 8, 9, 17, 35, 64])
def test_bvls_satisfies_kkt(bvls, K):
    M = 3001
    A, B = problem(M, K, seed=K)
    X = bvls(A, B, 0.0, 1.0)
    assert X.shape == (M, K) and X.dtype == torch.float64
    G = X @ A.T - B                                   # gradient A x - b per row
    scale = B.abs().max().item()
    tol = 1e-6 * scale
    lo, hi = X <= 1e-9, X >= 1 - 1e-9
    free = ~lo & ~hi
    assert torch.all((X >= -1e-9) & (X <= 1 + 1e-9))
    assert G[free].abs().max().item() < tol if free.any() else True
    assert torch.all(G[lo] > -tol)                    # at the lower bound the gradient points out
    assert torch.all(G[hi] < tol)
    # most rows hit at least one bound, so the pivoting path is exercised
    assert (lo | hi).any(1).float().mean().item() > 0.5


@pytest.mark.parametrize('K', [1, 4, 16, 40])
def test_bvls_inactive_bounds_match_dense_solve(bvls, K):
    A, B = problem(500, K, seed=100 + K, spread=0.05)
    X = bvls(A, B, -1e6, 1e6)
    ref = torch.linalg.solve(A, B.T).T
    torch.testing.assert_close(X, ref, rtol=1e-9, atol=1e-9)


def test_bvls_accepts_noncontiguous_inputs(bvls):
    A, B = problem(257, 5, seed=7)
    X = bvls(A.T.contiguous().T, B.T.contiguous().T, 0.0, 1.0)
    torch.testing.assert_close(X, bvls(A, B, 0.0, 1.0))


def test_bvls_singular_matrix_stays_finite(bvls):
    A, B = problem(128, 16, seed=11)
    A[:, -1] = A[:, 0]
    A[-1, :] = A[0, :]
    X = bvls(A, B, 0.0, 1.0)
    assert torch.isfinite(X).all()
