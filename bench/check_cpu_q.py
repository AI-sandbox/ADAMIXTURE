"""Fused vs. original CPU Q-pass gradient/Hessian (and P pass, loglik) on one dataset.

Usage: python bench/check_cpu_q.py --data sim.npz --k 5 [--threads 16]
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
    from adamixture.src.utils_c.cython import sqp, tools

    d = np.load(a.data)
    G = np.ascontiguousarray(d["Gp"])
    M, N, K = int(d["M"]), G.shape[1], a.k
    rng = np.random.default_rng(1)
    P0, Q0 = d["P"], d["Q"]
    if K > P0.shape[1]:
        P0 = np.concatenate([P0, rng.beta(0.5, 0.5, (M, K - P0.shape[1]))], 1)
        Q0 = np.concatenate([Q0, rng.dirichlet(np.ones(K - Q0.shape[1]), N) * 0.2], 1)
    P = np.ascontiguousarray(np.clip(P0[:, :K] + rng.normal(0, 0.01, (M, K)), 1e-5, 1 - 1e-5))
    Q = np.clip(Q0[:, :K] + rng.normal(0, 0.01, (N, K)), 1e-5, 1 - 1e-5)
    Q = np.ascontiguousarray(Q / Q.sum(1, keepdims=True))

    out = {}
    for fast in (False, True):
        sqp.set_fast(fast)
        tools.set_fast(fast)
        X = np.zeros((N, K, K))
        z = np.zeros((N, K))
        sqp.compute_grad_hess_Q(G, Q, P, X, z, M, N, K, 64)
        Pn = np.empty_like(P)
        sqp.update_p_sqp(G, Q, P, Pn, M, N, K)
        ll = tools.loglikelihood_packed(G.ctypes.data, M, N, P, Q)
        out[fast] = (X, z, Pn, ll)

    X0, z0, P0n, l0 = out[False]
    X1, z1, P1n, l1 = out[True]
    # Tangent-space (sum-zero) projections: what the simplex-constrained QP sees.
    B = np.linalg.svd(np.ones((1, K)), full_matrices=True)[2][1:].T  # K x (K-1)
    Xt0 = np.einsum("ka,nkl,lb->nab", B, X0, B)
    Xt1 = np.einsum("ka,nkl,lb->nab", B, X1, B)
    zt0, zt1 = z0 @ B, z1 @ B
    rel = lambda a, b: np.abs(a - b).max() / np.abs(b).max()  # noqa: E731
    print(f"xtx full rel {rel(X1, X0):.2e} | tangent rel {rel(Xt1, Xt0):.2e}")
    print(f"xtz full rel {rel(z1, z0):.2e} | tangent rel {rel(zt1, zt0):.2e}")
    per = np.abs(Xt1 - Xt0).reshape(N, -1).max(1) / np.abs(Xt0).reshape(N, -1).max(1)
    print(f"worst individual tangent Hessian rel err {per.max():.2e} (i={per.argmax()})")
    print(f"P update max|dP| {np.abs(P1n - P0n).max():.2e}")
    print(f"loglik {l1:.6f} vs {l0:.6f} (diff {l1 - l0:.2e})")


if __name__ == "__main__":
    main()
