"""Simulate admixed genotypes (Pritchard-Stephens-Donnelly model) for benchmarking.

G[m, n] ~ Binomial(2, sum_k P[m, k] * Q[n, k]) with
  - ancestral frequencies from a Balding-Nichols model around a uniform base frequency,
  - admixture proportions Q ~ Dirichlet(alpha),
  - optional missing rate (encoded as 3).

Writes a packed .npz (2-bit PLINK-style packing used internally by ADAMIXTURE)
plus the true P and Q so accuracy can be checked.

Usage:
  python bench/simulate.py --n 10000 --m 200000 --k 5 --out sim_10k_200k_k5.npz
"""
import argparse
import time

import numpy as np


def simulate(N, M, K, fst=0.1, alpha=0.5, missing=0.0, seed=0, block=20000):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.05, 0.95, size=M)
    a = base * (1 - fst) / fst
    b = (1 - base) * (1 - fst) / fst
    P = rng.beta(a[:, None], b[:, None], size=(M, K))
    np.clip(P, 1e-3, 1 - 1e-3, out=P)
    Q = rng.dirichlet(np.full(K, alpha), size=N)
    G = np.empty((M, N), dtype=np.uint8)
    for s in range(0, M, block):
        e = min(s + block, M)
        H = P[s:e] @ Q.T
        G[s:e] = rng.binomial(2, H).astype(np.uint8)
        if missing > 0:
            G[s:e][rng.random((e - s, N)) < missing] = 3
    return G, P, Q


def pack(G):
    """Pack M x N uint8 genotypes into ceil(M/4) x N (4 SNPs per byte, SNP m at bits 2*(m%4))."""
    M, N = G.shape
    Mb = (M + 3) // 4
    pad = Mb * 4 - M
    if pad:
        G = np.concatenate([G, np.zeros((pad, N), dtype=np.uint8)], axis=0)
    G4 = G.reshape(Mb, 4, N)
    return (G4[:, 0] | (G4[:, 1] << 2) | (G4[:, 2] << 4) | (G4[:, 3] << 6)).astype(np.uint8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--fst", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--missing", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = time.time()
    G, P, Q = simulate(a.n, a.m, a.k, a.fst, a.alpha, a.missing, a.seed)
    np.savez(a.out, Gp=pack(G), M=G.shape[0], P=P, Q=Q)
    print(f"simulated N={a.n} M={a.m} K={a.k} in {time.time() - t:.1f}s -> {a.out}")
