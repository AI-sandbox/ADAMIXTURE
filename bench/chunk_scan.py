"""Fused GPU kernel times (Q pass, P pass, log-likelihood) vs. the SNP chunk size, interleaved.

Usage: python bench/chunk_scan.py --data sim.npz --k 5 --chunks 8192 16384 32768 65536 0
(0 = the whole matrix in one launch). Reports the fastest of --reps rounds per setting.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import adamixture  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

from adamixture.model import fused_gpu  # noqa: E402
from adamixture.src import utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402


def timed(fn, n=5):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--chunks", type=int, nargs="+", default=[8192, 16384, 32768, 65536, 0])
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    d = np.load(a.data)
    Gp = np.ascontiguousarray(d["Gp"])
    M, N, K = int(d["M"]), Gp.shape[1], a.k
    utils.load_extensions(Device("gpu"))
    dev = torch.device("cuda")
    G = torch.from_numpy(Gp).to(dev)
    rng = np.random.default_rng(0)
    P = torch.tensor(rng.uniform(.05, .95, (M, K)), device=dev)
    Q = torch.tensor(rng.dirichlet([1.] * K, N), device=dev)
    XtXq = torch.zeros((N, K, K), dtype=torch.float64, device=dev)
    Xtzq = torch.zeros((N, K), dtype=torch.float64, device=dev)
    XtXp = torch.zeros((M, K, K), dtype=torch.float64, device=dev)
    Xtzp = torch.zeros((M, K), dtype=torch.float64, device=dev)
    chunks = [c if c > 0 else M for c in a.chunks]
    best = {c: [1e9, 1e9, 1e9] for c in chunks}
    for _ in range(2):  # warm up
        for c in chunks:
            fused_gpu.q_grad_hess(G, P, Q, M, XtXq, Xtzq, c)
            fused_gpu.p_grad_hess(G, P, Q, M, XtXp, Xtzp, c)
            fused_gpu.loglik(G, P, Q, M, c)
    for _ in range(a.reps):
        for c in chunks:
            tq = timed(lambda: fused_gpu.q_grad_hess(G, P, Q, M, XtXq, Xtzq, c))
            tp = timed(lambda: fused_gpu.p_grad_hess(G, P, Q, M, XtXp, Xtzp, c))
            tl = timed(lambda: fused_gpu.loglik_tensor(G, P, Q, M, c))
            b = best[c]
            best[c] = [min(b[0], tq), min(b[1], tp), min(b[2], tl)]
    print(f"N={N} M={M} K={K}")
    for c in chunks:
        q, p, l = best[c]
        print(f"chunk {c:7d}  Q-pass {q:6.2f} ms  P-pass {p:6.2f} ms  loglik {l:6.2f} ms  sweep+ll {q + p + l:6.2f}")


if __name__ == "__main__":
    main()
