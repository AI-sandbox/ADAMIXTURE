"""Time and check the experimental P-pass variants of bench/kexp/p_exp.cu against the
production kernel (torch.ops.fused_kernel.p_grad_hess), interleaved in shuffled order.

Usage: python bench/kexp/run_p_exp.py --data sim.npz --k 5 [--variants 0 2 15] [--bpsm 64]
                                      [--own 0 3 17] [--ny 0] [--reps 5]
--variants: tiled-layout variants (grid capped at bpsm blocks per SM);
--own: owner-layout variants (ny = individual chunks along grid.y, 0 = auto).
Built for K = 3, 5, 8.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import adamixture  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.cpp_extension import load  # noqa: E402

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
    ap.add_argument("--variants", type=int, nargs="+", default=list(range(16)))
    ap.add_argument("--bpsm", type=int, nargs="+", default=[64])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--fast-math", action="store_true")
    ap.add_argument("--own", type=int, nargs="*", default=[], help="owner-layout variants")
    ap.add_argument("--ny", type=int, nargs="+", default=[0], help="individual chunks (0 = auto)")
    a = ap.parse_args()
    flags = ["-O3"] + (["--use_fast_math"] if a.fast_math else [])
    ext = load(name="p_exp" + ("_fm" if a.fast_math else ""), sources=[os.path.join(HERE, "p_exp.cu")],
               verbose=False, extra_cuda_cflags=flags)
    d = np.load(a.data)
    Gp = np.ascontiguousarray(d["Gp"])
    M, N, K = int(d["M"]), Gp.shape[1], a.k
    utils.load_extensions(Device("gpu"))
    dev = torch.device("cuda")
    G = torch.from_numpy(Gp).to(dev)
    rng = np.random.default_rng(0)
    P = torch.tensor(rng.uniform(.05, .95, (M, K)), device=dev)
    Q = torch.tensor(rng.dirichlet([1.] * K, N), device=dev)
    Qt = fused_gpu.qt_float(Q)
    XtX0 = torch.zeros((M, K, K), dtype=torch.float64, device=dev)
    Xtz0 = torch.zeros((M, K), dtype=torch.float64, device=dev)
    XtX = torch.zeros_like(XtX0)
    Xtz = torch.zeros_like(Xtz0)
    base = lambda: torch.ops.fused_kernel.p_grad_hess(G, P, Qt, 0, M, XtX0, Xtz0)  # noqa: E731
    base()
    specs = [(v, b) for v in a.variants for b in a.bpsm]
    specs += [(100 + v, y) for v in a.own for y in a.ny]

    def call(v, b):
        if v >= 100:
            ext.p_own(G, P, Qt, 0, M, XtX, Xtz, v - 100, b)
        else:
            ext.p_exp(G, P, Qt, 0, M, XtX, Xtz, v, b)

    def label(v, b):
        return f"own {v - 100} ny {b:3d}" if v >= 100 else f"variant {v} bpsm {b:3d}"

    for v, b in specs:
        XtX.fill_(7.0)
        Xtz.fill_(7.0)
        call(v, b)
        torch.cuda.synchronize()
        eh = ((XtX - XtX0).abs().max() / XtX0.abs().max()).item()
        eg = ((Xtz - Xtz0).abs().max() / Xtz0.abs().max()).item()
        print(f"{label(v, b)}: max rel diff hess {eh:.2e} grad {eg:.2e}")
    fns = {("cur", 0): base}
    for v, b in specs:
        fns[(v, b)] = (lambda v=v, b=b: call(v, b))
    best = {s: 1e9 for s in fns}
    order = list(fns)
    for r in range(a.reps):
        rng.shuffle(order)
        for s in order:
            best[s] = min(best[s], timed(fns[s]))
    tb = best.pop(("cur", 0))
    print(f"N={N} M={M} K={K}  current kernel {tb:.2f} ms")
    for (v, b), t in best.items():
        print(f"  {label(v, b)}: {t:6.2f} ms  ({tb / t:.2f}x)")

if __name__ == "__main__":
    main()
