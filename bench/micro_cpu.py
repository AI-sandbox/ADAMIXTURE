"""Per-kernel CPU timings: Q SQP update, P SQP update, log-likelihood.

Usage: python bench/micro_cpu.py --data sim.npz --k 5 --threads 16 [--reps 3]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import adamixture  # noqa: E402,F401  (sets the thread-wait defaults, like the CLI)
import numpy as np  # noqa: E402
from adamixture.model.br_qn import q_hessian_block_size  # noqa: E402
from adamixture.src import utils  # noqa: E402


def timeit(fn, reps):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        out = fn()
    return (time.perf_counter() - t) / reps, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--save", default=None, help="save outputs (npz) for comparison")
    ap.add_argument("--compare", default=None, help="compare outputs with a saved npz")
    a = ap.parse_args()
    utils.set_cpu_threads(a.threads)
    from adamixture.src.utils_c.cython import sqp, tools

    d = np.load(a.data)
    G = np.ascontiguousarray(d["Gp"])
    M = int(d["M"])
    N = G.shape[1]
    K = a.k
    rng = np.random.default_rng(1)
    P0, Q0 = d["P"], d["Q"]
    if K > P0.shape[1]:
        P0 = np.concatenate([P0, rng.beta(0.5, 0.5, (M, K - P0.shape[1]))], 1)
        Q0 = np.concatenate([Q0, rng.dirichlet(np.ones(K - Q0.shape[1]), N) * 0.2], 1)
    P = np.ascontiguousarray(np.clip(P0[:, :K] + rng.normal(0, 0.01, (M, K)), 1e-5, 1 - 1e-5))
    Q = np.clip(Q0[:, :K] + rng.normal(0, 0.01, (N, K)), 1e-5, 1 - 1e-5)
    Q = np.ascontiguousarray(Q / Q.sum(1, keepdims=True))
    _, _, vt = np.linalg.svd(np.ones((1, K)), full_matrices=True)
    v_kk = np.ascontiguousarray(vt.T)
    qb = q_hessian_block_size(K)
    Qn = np.empty_like(Q)
    Pn = np.empty_like(P)
    print(f"N={N} M={M} K={K} threads={a.threads}")
    tq, _ = timeit(lambda: sqp.update_q_sqp(G, Q, Qn, P, None, None, v_kk, M, N, K, qb), a.reps)
    tp, _ = timeit(lambda: sqp.update_p_sqp(G, Q, P, Pn, M, N, K), a.reps)
    tl, ll = timeit(lambda: tools.loglikelihood_packed(G.ctypes.data, M, N, P, Q), a.reps)
    print(f"Q update {tq * 1e3:9.1f} ms | P update {tp * 1e3:9.1f} ms | loglik {tl * 1e3:9.1f} ms")
    if a.save:
        np.savez(a.save, Qn=Qn, Pn=Pn, ll=ll)
    if a.compare:
        r = np.load(a.compare)
        print(f"max|dQ| {np.abs(Qn - r['Qn']).max():.2e}  max|dP| {np.abs(Pn - r['Pn']).max():.2e}  "
              f"ll {ll:.4f} vs {float(r['ll']):.4f} (diff {ll - float(r['ll']):.4f})")


if __name__ == "__main__":
    main()
