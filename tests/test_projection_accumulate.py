"""The parallel pass that accumulates B = 0.5 G^T P, the dosage sums and the missing counts for projection."""

import numpy as np
import pytest

from adamixture.src import utils
from adamixture.src.utils_c import tools


@pytest.mark.parametrize(
    "M, N, K, rate",
    [(1, 1, 1, 0.0), (37, 5, 3, 0.1), (257, 65, 4, 0.0), (1001, 130, 7, 0.1), (5003, 700, 20, 0.3), (40, 9, 2, 1.0)],
)
def test_projection_accumulate_matches_numpy(M: int, N: int, K: int, rate: float) -> None:
    rng = np.random.default_rng(M + N + K)
    G = rng.integers(0, 3, size=(M, N)).astype(np.uint8)
    G[rng.random((M, N)) < rate] = 3
    P = rng.random((M, K))
    B, s, n_missing = np.empty((N, K)), np.empty(N), np.empty(N)
    tools.projection_accumulate(utils.ensure_packed(G, M), P, M, B, s, n_missing)
    dosage = np.where(G == 3, 0, G).astype(np.float64)
    np.testing.assert_allclose(B, 0.5 * dosage.T @ P, rtol=1e-12, atol=1e-9)
    np.testing.assert_array_equal(s, dosage.sum(axis=0))
    np.testing.assert_array_equal(n_missing, (G == 3).sum(axis=0))


def test_projection_accumulate_rejects_inconsistent_shapes() -> None:
    G = utils.ensure_packed(np.zeros((8, 4), dtype=np.uint8), 8)
    with pytest.raises(ValueError):
        tools.projection_accumulate(G, np.zeros((8, 3)), 8, np.empty((4, 2)), np.empty(4), np.empty(4))
    with pytest.raises(ValueError):
        tools.projection_accumulate(G, np.zeros((7, 3)), 8, np.empty((4, 3)), np.empty(4), np.empty(4))
