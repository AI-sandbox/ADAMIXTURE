"""Fused vs. original CPU EM / Adam-EM steps on one dataset.

Usage: python bench/check_cpu_em.py --data sim.npz --k 5 [--threads 16]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import adamixture  # noqa: E402,F401  (sets the thread-wait defaults, like the CLI)
import numpy as np  # noqa: E402
from adamixture.src import utils  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    utils.set_cpu_threads(a.threads)
    from adamixture.src.utils_c.cython import em

    d = np.load(a.data)
    G = np.ascontiguousarray(d["Gp"])
    M, N, K = int(d["M"]), G.shape[1], a.k
    rng = np.random.default_rng(1)
    P0, Q0 = d["P"], d["Q"]
    if K > P0.shape[1]:
        P0 = np.concatenate([P0, rng.beta(0.5, 0.5, (M, K - P0.shape[1]))], 1)
        Q0 = np.concatenate([Q0, rng.dirichlet(np.ones(K - Q0.shape[1]), N) * 0.2], 1)
    P = np.ascontiguousarray(np.clip(P0[:, :K] + rng.normal(0, 0.05, (M, K)), 1e-5, 1 - 1e-5))
    Q = np.clip(Q0[:, :K] + rng.normal(0, 0.05, (N, K)), 1e-5, 1 - 1e-5)
    Q = np.ascontiguousarray(Q / Q.sum(1, keepdims=True))
    inv_q_bat = np.empty(N)
    em.precompute_inv_q_bat_packed(G, inv_q_bat, M, N)
    mP, vP = rng.normal(0, 1e-3, (M, K)), rng.random((M, K)) * 1e-6
    mQ, vQ = rng.normal(0, 1e-3, (N, K)), rng.random((N, K)) * 1e-6

    out = {}
    for fast in (False, True):
        em.set_fast(fast)
        r = {}
        Pa, Qa, T = P.copy(), Q.copy(), np.empty_like(Q)
        em.em_step_inplace(G, Pa, Qa, T, inv_q_bat, K, M, N)
        r["em P"], r["em Q"] = Pa, Qa
        Pa, Qa = P.copy(), Q.copy()
        m1, v1, m2, v2 = mP.copy(), vP.copy(), mQ.copy(), vQ.copy()
        em.adam_em_step_inplace(G, Pa, Qa, m1, v1, m2, v2, T, inv_q_bat,
                                0.005, 0.8, 0.88, 1e-8, 3, K, M, N)
        r["adam P"], r["adam Q"], r["adam vP"] = Pa, Qa, v1
        P1, Q1 = np.empty_like(P), np.empty_like(Q)
        r["ll"] = em.em_targets_with_ll(G, P.copy(), P1, Q, Q1, T, inv_q_bat, K, M, N)
        r["tgt P"], r["tgt Q"] = P1, Q1
        out[fast] = r

    for key in out[False]:
        x0, x1 = out[False][key], out[True][key]
        if key == "ll":
            print(f"{key:8s} {x1:.6f} vs {x0:.6f} (diff {x1 - x0:.2e})")
        else:
            dx = np.abs(x1 - x0)
            print(f"{key:8s} max|d| {dx.max():.2e}  median {np.median(dx):.2e}  "
                  f"rel {dx.max() / np.abs(x0).max():.2e}")


if __name__ == "__main__":
    main()
