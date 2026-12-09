"""End-to-end GPU benchmark of ADAMIXTURE on simulated data.

Mirrors adamixture.src.main for a single K (n_inits=1): setup (freqs + SVD),
ALS initialization, then the selected solver. Times each phase with CUDA syncs,
reports the final log-likelihood (float64, computed on CPU for a common yardstick)
and accuracy vs. the simulated truth.

Usage:
  python bench/bench.py --data sim.npz --k 5 [--algorithm brqn|sqpjump|adamem] [--save out.npz]
"""
import argparse
import json
import logging
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Import the package first, like the CLI: it sets the OpenMP / OpenBLAS
# thread-wait defaults, which only take effect before those libraries load.
import adamixture  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from simulate import pack  # noqa: E402

from adamixture.src import utils  # noqa: E402
from adamixture.src.adamixture import run_als, setup, train_k  # noqa: E402


class PhaseTimer(logging.Handler):
    """Captures the solver's per-iteration log lines (to count iterations)."""
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def best_perm_rmse(Q_est, Q_true):
    from itertools import permutations
    K = Q_true.shape[1]
    if Q_est.shape[1] != K:
        return None  # only meaningful at the simulated K
    if K > 8:
        # greedy matching by correlation
        C = np.corrcoef(Q_est.T, Q_true.T)[:K, K:]
        perm = np.argmax(C, axis=0)
    else:
        best, perm = np.inf, None
        for p in permutations(range(K)):
            r = np.sqrt(np.mean((Q_est[:, p] - Q_true) ** 2))
            if r < best:
                best, perm = r, p
        perm = np.array(perm)
    return float(np.sqrt(np.mean((Q_est[:, perm] - Q_true) ** 2)))


def _rss_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--algorithm", default="brqn", choices=["brqn", "sqpjump", "adamem"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk_size", type=int, default=8192)
    ap.add_argument("--max_iter", type=int, default=10000)
    ap.add_argument("--save", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--json", default=None, help="append a JSON result line to this file")
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = library default)")
    a = ap.parse_args()
    cpu = a.device == "cpu"
    if a.threads > 0:
        utils.set_cpu_threads(a.threads)

    def sync():
        if not cpu:
            torch.cuda.synchronize()

    logging.basicConfig(stream=sys.stdout, level=logging.WARNING if a.quiet else logging.INFO,
                        format="%(message)s", force=True)
    cap = PhaseTimer()
    logging.getLogger().addHandler(cap)
    logging.getLogger().setLevel(logging.INFO)
    if a.quiet:
        for h in logging.getLogger().handlers:
            if isinstance(h, logging.StreamHandler) and not isinstance(h, PhaseTimer):
                h.setLevel(logging.WARNING)

    d = np.load(a.data)
    G_packed_np, Q_true = np.ascontiguousarray(d["Gp"]), d["Q"]
    M = int(d["M"])
    N = G_packed_np.shape[1]
    K = a.k
    G = G_packed_np.copy() if cpu else torch.from_numpy(G_packed_np.copy())

    sync()
    times = {}
    t0 = time.time()

    t = time.time()
    device_obj, tpb, f, U, S, V, G = setup(G, N, M, K, a.seed, 5, 1e-1, a.chunk_size, a.device,
                                           original=(a.algorithm != "adamem"), init_original="svd")
    sync()
    times["setup_svd"] = time.time() - t

    t = time.time()
    P0, Q0, init_ll = run_als(G, U, S, V, f, a.seed, M, N, K, 1000, 1e-4, 0.8, 3,
                              device_obj, a.chunk_size, tpb)
    sync()
    times["als"] = time.time() - t
    del U, S, V

    t = time.time()
    n_lines0 = len(cap.lines)
    P, Q = train_k(G, N, M, K, None, None, None, None, a.seed, 0.005, 0.80, 0.88, 1e-8,
                   a.max_iter, 5, 1000, 1e-4, 0.5, 1e-4, a.chunk_size, 3, 0.1,
                   device_obj, tpb, original=(a.algorithm != "adamem"), rtol=0.1, Q_hist=3,
                   init_original="svd", P_init=P0, Q_init=Q0, solver=a.algorithm)
    sync()
    times["solver"] = time.time() - t
    times["total"] = time.time() - t0
    iters = sum(1 for ln in cap.lines[n_lines0:] if ln.strip().startswith("Iteration"))

    P_np = np.asarray(P, dtype=np.float64) if isinstance(P, np.ndarray) else P.detach().cpu().double().numpy()
    Q_np = np.asarray(Q, dtype=np.float64) if isinstance(Q, np.ndarray) else Q.detach().cpu().double().numpy()
    from adamixture.src.utils_c import tools
    ll = tools.loglikelihood_packed(G_packed_np.ctypes.data, M, N, np.ascontiguousarray(P_np),
                                    np.ascontiguousarray(Q_np))
    rmse = best_perm_rmse(Q_np, Q_true)
    res = dict(tag=a.tag, N=N, M=M, K=K, algorithm=a.algorithm, iters=iters,
               init_ll=float(init_ll), final_ll=float(ll), q_rmse_vs_truth=rmse,
               device=a.device, threads=a.threads,
               peak_mem_gb=(_rss_gb() if cpu else torch.cuda.max_memory_allocated() / 1e9),
               **{f"t_{k}": round(v, 3) for k, v in times.items()})
    print("RESULT " + json.dumps(res))
    if a.json:
        with open(a.json, "a") as fh:
            fh.write(json.dumps(res) + "\n")
    if a.save:
        np.savez(a.save, P=P_np, Q=Q_np, ll=ll)


if __name__ == "__main__":
    main()
