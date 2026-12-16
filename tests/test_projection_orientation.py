"""Projection must not depend on which allele a P matrix describes.

Round trip on synthetic data. P holds the frequency of the counted allele in the
training encoding. Held-out genotypes can arrive in the complementary encoding,
because the reader flips a matrix whose own mean dosage is >= 0.5. Projection
must recover the same ancestry for either encoding and either orientation of P.
"""

import numpy as np
import pytest

from adamixture.src.projection import optimize_projection_cpu

K = 3
N_PER_POP = 20
M = 800
CHUNK = 128


def _simulate(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    p = np.clip(rng.beta(0.5, 0.5, size=(M, K)), 0.05, 0.95)
    pop = np.repeat(np.arange(K), N_PER_POP)
    G = rng.binomial(2, p[:, pop]).astype(np.uint8)
    return G, p, pop


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_projection_recovers_ancestry_for_either_encoding_and_p_orientation(seed: int) -> None:
    G, p, pop = _simulate(seed)
    truth = np.eye(K)[pop]

    results = {}
    for name, G_target in (("same", G), ("complement", (2 - G).astype(np.uint8))):
        for p_name, P in (("p", p), ("1-p", 1.0 - p)):
            Q = optimize_projection_cpu(G_target, P, chunk_size=CHUNK, K=K, M=M, N=G.shape[1])
            results[(name, p_name)] = Q
            assert np.mean(Q.argmax(axis=1) == pop) == 1.0, (name, p_name)
            assert np.mean(np.abs(Q - truth)) < 0.05, (name, p_name)

    # The same individuals must give the same answer whichever way P is written.
    for name in ("same", "complement"):
        np.testing.assert_allclose(results[(name, "p")], results[(name, "1-p")], atol=1e-6)


def test_align_orientation_false_uses_p_exactly_as_given() -> None:
    G, p, pop = _simulate(7)
    G_complement = (2 - G).astype(np.uint8)
    Q = optimize_projection_cpu(G_complement, p, chunk_size=CHUNK, K=K, M=M, N=G.shape[1],
                                align_orientation=False)
    # Encoding and P disagree, so with alignment off the fit must be poor.
    assert np.mean(Q.argmax(axis=1) == pop) < 0.5


def test_projection_gpu_recovers_ancestry_for_either_p_orientation() -> None:
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        pytest.skip("Neither CUDA nor MPS is available")

    from adamixture.src import utils
    from adamixture.src.projection import optimize_projection_gpu

    utils.load_extensions(device)
    dtype = utils.get_dtype(device)
    G, p, pop = _simulate(1)
    truth = np.eye(K)[pop]
    G_packed = utils.ensure_packed(G, M)
    G_t = torch.from_numpy(G_packed).to(device)

    results = {}
    for p_name, P in (("p", p), ("1-p", 1.0 - p)):
        P_t = torch.tensor(P, dtype=dtype, device=device)
        Q_t = optimize_projection_gpu(G_t, P_t, chunk_size=CHUNK, K=K, M=M, N=G.shape[1], device=device)
        Q = Q_t.cpu().numpy()
        results[p_name] = Q
        assert np.mean(Q.argmax(axis=1) == pop) == 1.0, p_name
        assert np.mean(np.abs(Q - truth)) < 0.05, p_name

    np.testing.assert_allclose(results["p"], results["1-p"], atol=1e-4)
