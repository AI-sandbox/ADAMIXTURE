"""Time the fused Adam-EM statistics pass (em_stats) and the P pass.

--nopin builds a private copy of fused_kernel.cu with pin_reg() made a no-op (to
measure the effect of the register pin); otherwise the normal extension is used.
Usage: python bench/kexp/em_time.py --data sim.npz --k 5 [--nopin]
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from adamixture.model import fused_gpu  # noqa: E402
from adamixture.src import utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402


def timed(fn, n=5):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[5])
    ap.add_argument("--nopin", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    if a.nopin:
        from torch.utils.cpp_extension import load
        src = open(os.path.join(ROOT, "adamixture/src/utils_c/cuda/fused_kernel.cu")).read()
        src = src.replace('asm volatile("" : "+f"(x));', "(void)x;")
        tmp = os.path.expanduser("~/.cache/adx_fk_nopin.cu")
        with open(tmp, "w") as fh:
            fh.write(src)
        load(name="fk_nopin", sources=[tmp], extra_cuda_cflags=["-O3"], is_python_module=False)
    else:
        utils.load_extensions(Device("gpu"))
    d = np.load(a.data)
    Gp = np.ascontiguousarray(d["Gp"])
    M, N = int(d["M"]), Gp.shape[1]
    dev = torch.device("cuda")
    G = torch.from_numpy(Gp).to(dev)
    rng = np.random.default_rng(0)
    for K in a.k:
        P = torch.tensor(rng.uniform(.05, .95, (M, K)), device=dev)
        Q = torch.tensor(rng.dirichlet([1.] * K, N), device=dev)
        A = torch.empty((M, K), dtype=torch.float64, device=dev)
        B = torch.empty_like(A)
        T = torch.empty((N, K), dtype=torch.float64, device=dev)
        XtX = torch.empty((M, K, K), dtype=torch.float64, device=dev)
        Xtz = torch.empty((M, K), dtype=torch.float64, device=dev)
        te = tp = 1e9
        for _ in range(a.reps):
            te = min(te, timed(lambda: fused_gpu.em_stats(G, P, Q, M, A, B, T, M)))
            tp = min(tp, timed(lambda: fused_gpu.p_grad_hess(G, P, Q, M, XtX, Xtz, M)))
        print(f"K={K:2d} {'nopin' if a.nopin else 'pin  '}: em_stats {te:6.2f} ms  P-pass {tp:6.2f} ms")


if __name__ == "__main__":
    main()
