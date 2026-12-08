"""Run one fused pass (for Nsight Compute profiling). Usage: one_pass.py data.npz K {q,p,l,e}"""
import sys

import numpy as np
import torch

from adamixture.model import fused_gpu
from adamixture.src import utils
from adamixture.src.compat import Device

utils.load_extensions(Device("gpu"))
d = np.load(sys.argv[1])
K = int(sys.argv[2])
which = sys.argv[3]
dev = torch.device("cuda")
G = torch.from_numpy(np.ascontiguousarray(d["Gp"])).to(dev)
M = int(d["M"])
N = G.shape[1]
P = torch.tensor(np.clip(d["P"][:, :K], 1e-5, 1 - 1e-5), dtype=torch.float64, device=dev)
Q = torch.tensor(d["Q"][:, :K], dtype=torch.float64, device=dev)
Q = Q / Q.sum(1, keepdim=True)
if which == "q":
    fused_gpu.q_grad_hess(G, P, Q, M, torch.zeros(N, K, K, dtype=torch.float64, device=dev),
                          torch.zeros(N, K, dtype=torch.float64, device=dev), 8192)
elif which == "p":
    fused_gpu.p_grad_hess(G, P, Q, M, torch.zeros(M, K, K, dtype=torch.float64, device=dev),
                          torch.zeros(M, K, dtype=torch.float64, device=dev), 8192)
elif which == "l":
    fused_gpu.loglik(G, P, Q, M, 8192)
elif which == "e":
    z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev)  # noqa: E731
    fused_gpu.em_stats(G, P, Q, M, z(M, K), z(M, K), z(N, K), 8192)
torch.cuda.synchronize()
