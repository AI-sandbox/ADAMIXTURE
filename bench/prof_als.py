"""Profile one ALS initialisation run on GPU (top CUDA ops)."""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adamixture.model.als_gpu import ALS_gpu  # noqa: E402
from adamixture.src.adamixture import setup  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--k", type=int, default=12)
a = ap.parse_args()
d = np.load(a.data)
M = int(d["M"])
G = torch.from_numpy(np.ascontiguousarray(d["Gp"]).copy())
N = G.shape[1]
dev_obj, tpb, f, U, S, V, G = setup(G, N, M, a.k, 42, 5, 1e-1, 8192, "gpu", original=True, init_original="svd")
dev = torch.device("cuda")
U, S, V = U.contiguous(), S.contiguous(), V.contiguous()
ALS_gpu(U, S, V, f, 42, M, a.k, 1000, 1e-4, dev, beta=0.8)  # warm-up
torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
    ALS_gpu(U, S, V, f, 42, M, a.k, 1000, 1e-4, dev, beta=0.8)
    torch.cuda.synchronize()
ev = sorted(prof.key_averages(), key=lambda e: -e.cpu_time_total)
for e in ev[:18]:
    print(f"{e.key[:60]:60s} dev {e.device_time_total/1e3:9.2f} ms  cpu {e.cpu_time_total/1e3:9.2f} ms  n={e.count}")
