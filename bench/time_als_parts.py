"""Time the pieces of one ALS iteration on GPU."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adamixture.src import utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402

utils.load_extensions(Device("gpu"))
dev = torch.device("cuda")
M, N, K, L = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), 22
g = torch.Generator(device=dev).manual_seed(0)
Z = torch.randn((M, L), generator=g, device=dev, dtype=torch.float64)
V = torch.randn((N, L), generator=g, device=dev, dtype=torch.float64)
f = torch.rand(M, generator=g, device=dev, dtype=torch.float64)
Q = torch.rand((N, K), generator=g, device=dev, dtype=torch.float64)
P = torch.rand((M, K), generator=g, device=dev, dtype=torch.float64)
w2 = torch.rand(M, generator=g, device=dev, dtype=torch.float64)
Z_w2_T = (Z * w2.unsqueeze(1)).T
f_w2 = (f * w2).reshape(1, -1)
bvls = torch.ops.bvls_kernel.batch_bvls_bpp_cuda


def t(name, fn, reps=20):
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    print(f"{name:28s} {(time.time() - t0) / reps * 1e3:8.3f} ms")


A_q = Q.T @ Q
B_p = 0.5 * (Z @ (V.T @ Q)) + torch.outer(f, Q.sum(0))
A_p = P.T @ (w2.unsqueeze(1) * P)
B_q = 0.5 * (V @ (Z_w2_T @ P)) + (f_w2 @ P)
t("P targets (matmuls)", lambda: 0.5 * (Z @ (V.T @ Q)) + torch.outer(f, Q.sum(0)))
t("Q targets (matmuls)", lambda: 0.5 * (V @ (Z_w2_T @ P)) + (f_w2 @ P))
t("bvls P (M rows)", lambda: bvls(A_q, B_p, 0.0, 1.0))
t("bvls Q (N rows)", lambda: bvls(A_p, B_q, 0.0, 1.0))
t("rmse + item", lambda: (torch.sqrt(torch.mean((Q - Q) ** 2)) < 1e-4).item())
