"""Check the fused Adam-EM statistics against the reference torch math and time both.

Usage: python bench/check_em.py --data sim.npz --k 5
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adamixture.model import em_adam_gpu, fused_gpu  # noqa: E402
from adamixture.src import utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402


def timed(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / reps * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--chunk_size", type=int, default=8192)
    a = ap.parse_args()
    utils.load_extensions(Device("gpu"))
    d = np.load(a.data)
    M = int(d["M"])
    dev = torch.device("cuda")
    G = torch.from_numpy(np.ascontiguousarray(d["Gp"])).to(dev)
    N = G.shape[1]
    K = a.k
    gen = torch.Generator(device=dev).manual_seed(0)
    P = torch.rand((M, K), generator=gen, device=dev, dtype=torch.float64) * 0.98 + 0.01
    Q = torch.rand((N, K), generator=gen, device=dev, dtype=torch.float64) + 0.05
    Q /= Q.sum(1, keepdim=True)

    A = torch.zeros((M, K), dtype=torch.float64, device=dev)
    B = torch.zeros_like(A)
    T = torch.zeros((N, K), dtype=torch.float64, device=dev)
    C = torch.zeros(N, dtype=torch.float64, device=dev)
    fused_gpu.em_stats(G, P, Q, M, A, B, T, a.chunk_size, counts=C)

    # Reference (float64 torch on unpacked chunks)
    unpacker = utils.get_unpacker(dev, utils.get_tuning_params(dev))
    Ar = torch.zeros_like(A); Br = torch.zeros_like(B); Tr = torch.zeros_like(T)
    Cr = torch.zeros(N, dtype=torch.float64, device=dev)

    def ref():
        Ar.zero_(); Br.zero_(); Tr.zero_(); Cr.zero_()
        for i in range(0, M, a.chunk_size):
            e = min(i + a.chunk_size, M)
            Gc = unpacker(G, i, e - i, M)
            Ap, Bp, Tp, Tsp, qp = em_adam_gpu.em_batch_math(Gc, P[i:e], Q, torch.float64, True)
            Ar[i:e] = Ap; Br[i:e] = Bp; Tr.add_(Tp); Tr.add_(Tsp); Cr.add_(qp)

    ref()
    for name, x, r in (("A", A, Ar), ("B", B, Br), ("T", T, Tr), ("2*count", 2 * C, Cr)):
        rel = ((x - r).abs().max() / r.abs().max()).item()
        print(f"{name}: max rel err {rel:.2e}")
    tf = timed(lambda: fused_gpu.em_stats(G, P, Q, M, A, B, T, a.chunk_size))
    tr = timed(ref, reps=2)
    print(f"em_stats fused {tf:.2f} ms  ref {tr:.1f} ms  ({tr / tf:.0f}x)")


if __name__ == "__main__":
    main()
