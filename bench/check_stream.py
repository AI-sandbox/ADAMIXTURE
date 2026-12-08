"""Check that the fused kernels give the same results with G streamed from the CPU."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adamixture.model import fused_gpu  # noqa: E402
from adamixture.src import utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402

utils.load_extensions(Device("gpu"))
d = np.load(sys.argv[1])
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
M = int(d["M"])
dev = torch.device("cuda")
Gc = torch.from_numpy(np.ascontiguousarray(d["Gp"]))
Gg = Gc.to(dev)
N = Gc.shape[1]
g = torch.Generator(device=dev).manual_seed(0)
P = torch.rand((M, K), generator=g, device=dev, dtype=torch.float64) * 0.98 + 0.01
Q = torch.rand((N, K), generator=g, device=dev, dtype=torch.float64) + 0.05
Q /= Q.sum(1, keepdim=True)
cs = 4096 + 4  # chunk boundaries that are not powers of two (multiple of 4)


def run(G):
    out = {}
    XtXq = torch.zeros((N, K, K), dtype=torch.float64, device=dev); Xtzq = torch.zeros((N, K), dtype=torch.float64, device=dev)
    fused_gpu.q_grad_hess(G, P, Q, M, XtXq, Xtzq, cs)
    XtXp = torch.zeros((M, K, K), dtype=torch.float64, device=dev); Xtzp = torch.zeros((M, K), dtype=torch.float64, device=dev)
    fused_gpu.p_grad_hess(G, P, Q, M, XtXp, Xtzp, cs)
    A = torch.zeros((M, K), dtype=torch.float64, device=dev); B = torch.zeros_like(A)
    T = torch.zeros((N, K), dtype=torch.float64, device=dev); C = torch.zeros(N, dtype=torch.float64, device=dev)
    fused_gpu.em_stats(G, P, Q, M, A, B, T, cs, counts=C)
    out.update(XtXq=XtXq, Xtzq=Xtzq, XtXp=XtXp, Xtzp=Xtzp, A=A, B=B, T=T, C=C,
               f=fused_gpu.frequencies(G, M, cs, dev),
               ll=fused_gpu.loglik_tensor(G, P, Q, M, cs))
    return out


a, b = run(Gg), run(Gc)
for k in a:
    den = a[k].abs().max().clamp_min(1e-30)
    print(f"{k:5s} max rel diff {((a[k] - b[k]).abs().max() / den).item():.2e}")
