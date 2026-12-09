"""GPU randomized-SVD timing: setup phases, whole SVD, and the individual passes.

    python bench/kexp/svd_time.py --data sim.npz --k 5 [--reps 10]
"""
import argparse
import logging
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from adamixture.model import fused_gpu  # noqa: E402
from adamixture.model.svd_gpu import SVD_gpu, eigSVD_gpu  # noqa: E402
from adamixture.src import utils  # noqa: E402
from adamixture.src.adamixture import setup  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--chunk_size", type=int, default=8192)
a = ap.parse_args()

d = np.load(a.data)
M = int(d["M"])
G = torch.from_numpy(np.ascontiguousarray(d["Gp"]).copy())
N = G.shape[1]

torch.cuda.init()
torch.zeros(1, device="cuda")
torch.cuda.synchronize()
t = time.time()
dev_obj, tpb, f, U, S, V, G = setup(G, N, M, a.k, 42, 5, 1e-1, a.chunk_size, "gpu",
                                    original=True, init_original="svd")
torch.cuda.synchronize()
print(f"setup incl. SVD (first call): {time.time() - t:.3f} s")
dev = torch.device("cuda")


def cuda_time(fn, reps):
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    e1.synchronize()
    return e0.elapsed_time(e1) / reps


logging.disable(logging.CRITICAL)
for _ in range(2):
    torch.cuda.synchronize()
    t = time.time()
    SVD_gpu(G, N, M, f, a.k, 42, 5, 1e-1, a.chunk_size, dev, tpb)
    torch.cuda.synchronize()
    print(f"SVD_gpu warm: {time.time() - t:.3f} s")

t = time.time()
torch.cuda.synchronize()
f2 = utils.calculate_frequencies_gpu(G, M, a.chunk_size, dev_obj, tpb)
torch.cuda.synchronize()
print(f"frequencies: {(time.time() - t) * 1e3:.2f} ms")

L = max(a.k + 10, 20)
f32 = f.to(torch.float32)
w = 1.0 / torch.sqrt(2.0 * torch.clamp(f32 * (1.0 - f32), min=1e-4))
Vb = torch.randn(N, L, device=dev)
Ub = torch.randn(M, L, device=dev)
ms_xv = cuda_time(lambda: fused_gpu.svd_xv(G, f32, w, Vb, M, a.chunk_size), a.reps)
ms_xtu = cuda_time(lambda: fused_gpu.svd_xtu(G, f32, w, Ub, M, N, a.chunk_size), a.reps)
A = fused_gpu.svd_xtu(G, f32, w, Ub, M, N, a.chunk_size)
ms_eig_n = cuda_time(lambda: eigSVD_gpu(A.T), a.reps)
B = fused_gpu.svd_xv(G, f32, None, Vb, M, a.chunk_size)
ms_eig_m = cuda_time(lambda: eigSVD_gpu(B.T), a.reps)
ms_randn = cuda_time(lambda: torch.randn((M, L), device=dev), a.reps)
gbytes = G.numel() / 1e9
print(f"N={N} M={M} L={L} (padded {fused_gpu.svd_rank_bucket(L)}), packed G {gbytes:.2f} GB")
print(f"svd_xv   {ms_xv:7.2f} ms  ({gbytes / ms_xv * 1e3:6.1f} GB/s)")
print(f"svd_xtu  {ms_xtu:7.2f} ms  ({gbytes / ms_xtu * 1e3:6.1f} GB/s)")
print(f"eigSVD N x L {ms_eig_n:7.2f} ms   eigSVD M x L {ms_eig_m:7.2f} ms   randn M x L {ms_randn:6.2f} ms")
