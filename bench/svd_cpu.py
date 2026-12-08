"""Times the CPU randomized SVD (and checks it against a reference run).

Usage: python bench/svd_cpu.py --data sim.npz --k 5 [--threads 16] [--chunk 8192 ...]
"""
import argparse
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import adamixture  # noqa: E402,F401  (sets the thread-wait defaults, like the CLI)
import numpy as np  # noqa: E402
from adamixture.src import utils  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chunk", type=int, nargs="+", default=[8192])
    ap.add_argument("--power", type=int, default=5)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    utils.set_cpu_threads(a.threads)
    from adamixture.model.svd import RSVD

    if not a.verbose:
        logging.getLogger("adamixture.model.svd").setLevel(logging.WARNING)
    d = np.load(a.data)
    G = np.ascontiguousarray(d["Gp"])
    M, N = int(d["M"]), G.shape[1]
    f = np.ascontiguousarray(utils.calculate_frequencies_cpu(G, M, N, 8192), dtype=np.float32)
    ref = None
    for chunk in a.chunk:
        best = 1e9
        for _ in range(a.reps):
            t0 = time.perf_counter()
            U, S, V = RSVD(G, N, M, f, a.k, 42, a.power, 1e-1, chunk)
            best = min(best, time.perf_counter() - t0)
        if ref is None:
            ref = (U, S, V)
        su = np.abs(np.abs(np.sum(U * ref[0], 0)) / (np.linalg.norm(U, axis=0) * np.linalg.norm(ref[0], axis=0)) - 1).max()
        print(f"chunk {chunk:6d}: {best:.3f} s   S {np.array2string(S[:a.k], precision=1)}  "
              f"|S-Sref|/S {np.abs(S - ref[1]).max() / ref[1].max():.1e}  U cos err {su:.1e}")


if __name__ == "__main__":
    main()
