"""Component micro-benchmark: original PyTorch (float64) passes vs fused kernels.

Times Q-pass, P-pass, log-likelihood and SQP solves at a realistic point
(the simulated truth, slightly perturbed) and reports max relative differences.

Usage: python bench/micro.py --data sim.npz --k 5
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adamixture.model import br_qn_gpu as brqn  # noqa: E402
from adamixture.model import fused_gpu  # noqa: E402
from adamixture.src import utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402


def timeit(fn, reps=3):
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        out = fn()
    torch.cuda.synchronize()
    return (time.time() - t) / reps, out


def rel(a, b):
    a = a.double()
    b = b.double()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--chunk_size", type=int, default=8192)
    ap.add_argument("--skip_ref", action="store_true")
    a = ap.parse_args()

    dev = torch.device("cuda")
    utils.load_extensions(Device("gpu"))
    tpb = utils.get_tuning_params(dev)
    d = np.load(a.data)
    Gp = torch.from_numpy(np.ascontiguousarray(d["Gp"])).to(dev)
    M = int(d["M"])
    N = Gp.shape[1]
    K = a.k
    rng = np.random.default_rng(1)
    P0, Q0 = d["P"], d["Q"]
    if K > P0.shape[1]:  # more components than simulated: pad with random ones
        P0 = np.concatenate([P0, rng.beta(0.5, 0.5, (M, K - P0.shape[1]))], 1)
        Q0 = np.concatenate([Q0, rng.dirichlet(np.ones(K - Q0.shape[1]), N) * 0.2], 1)
    P = np.clip(P0[:, :K] + rng.normal(0, 0.01, (M, K)), 1e-5, 1 - 1e-5)
    Q = np.clip(Q0[:, :K] + rng.normal(0, 0.01, (N, K)), 1e-5, 1 - 1e-5)
    Q /= Q.sum(1, keepdims=True)
    P = torch.tensor(P, dtype=torch.float64, device=dev)
    Q = torch.tensor(Q, dtype=torch.float64, device=dev)
    cs = a.chunk_size
    unpacker = utils.get_unpacker(dev, tpb)
    print(f"N={N} M={M} K={K}")

    XtXq = torch.zeros((N, K, K), dtype=torch.float64, device=dev)
    Xtzq = torch.zeros((N, K), dtype=torch.float64, device=dev)
    XtXp = torch.zeros((M, K, K), dtype=torch.float64, device=dev)
    Xtzp = torch.zeros((M, K), dtype=torch.float64, device=dev)
    fXtXq, fXtzq, fXtXp, fXtzp = [torch.zeros_like(x) for x in (XtXq, Xtzq, XtXp, Xtzp)]

    tf_q, _ = timeit(lambda: fused_gpu.q_grad_hess(Gp, P, Q, M, fXtXq, fXtzq, cs))
    tf_p, _ = timeit(lambda: fused_gpu.p_grad_hess(Gp, P, Q, M, fXtXp, fXtzp, cs))
    tf_l, fl = timeit(lambda: fused_gpu.loglik(Gp, P, Q, M, cs))
    print(f"fused   Q-pass {tf_q*1e3:8.2f} ms | P-pass {tf_p*1e3:8.2f} ms | loglik {tf_l*1e3:8.2f} ms")

    if not a.skip_ref:
        utils._FUSED_AVAILABLE = False  # force the original PyTorch float64 path
        tr_q, _ = timeit(lambda: brqn.compute_grad_hess_Q_gpu(Gp, Q, P, XtXq, Xtzq, M, cs, unpacker, torch.float64), 2)
        tr_p, _ = timeit(lambda: brqn.compute_grad_hess_P_gpu(Gp, Q, P, XtXp, Xtzp, M, cs, unpacker, torch.float64), 2)
        from adamixture.model.em_adam_gpu import loglikelihood_gpu
        tr_l, rl = timeit(lambda: loglikelihood_gpu(Gp, P, Q, M, N, cs, dev, tpb), 2)
        print(f"torch64 Q-pass {tr_q*1e3:8.2f} ms | P-pass {tr_p*1e3:8.2f} ms | loglik {tr_l*1e3:8.2f} ms")
        print(f"speedup Q {tr_q/tf_q:6.1f}x | P {tr_p/tf_p:6.1f}x | ll {tr_l/tf_l:6.1f}x")
        print(f"rel err Q-hess {rel(fXtXq, XtXq):.2e} Q-grad {rel(fXtzq, Xtzq):.2e} "
              f"P-hess {rel(fXtXp, XtXp):.2e} P-grad {rel(fXtzp, Xtzp):.2e} "
              f"ll {fl:.3f} vs {rl:.3f} (diff {fl - rl:.4f})")
        utils._FUSED_AVAILABLE = True
        # Log-likelihood *differences* between nearby points (what the solver compares).
        P2 = (P + 1e-4 * torch.randn_like(P)).clamp(1e-5, 1 - 1e-5)
        f2 = fused_gpu.loglik(Gp, P2, Q, M, cs)
        utils._FUSED_AVAILABLE = False
        r2 = loglikelihood_gpu(Gp, P2, Q, M, N, cs, dev, tpb)
        utils._FUSED_AVAILABLE = True
        print(f"ll delta: fused {f2 - fl:.4f} vs ref {r2 - rl:.4f} (error {(f2 - fl) - (r2 - rl):.4f})")

    # SQP solves
    ones_K = torch.ones((1, K), dtype=torch.float64)
    _, _, vt = torch.linalg.svd(ones_K, full_matrices=True)
    v_kk = vt.t().to(device=dev, dtype=torch.float64).contiguous()
    nq = (-fXtzq).contiguous()
    np_ = (-fXtzp).contiguous()
    ts_q, Qn = timeit(lambda: torch.ops.sqp_kernel.sqp_solve_q_cuda(fXtXq, nq, Q, v_kk, N, K))
    ts_p, Pn = timeit(lambda: torch.ops.sqp_kernel.sqp_solve_p_cuda(fXtXp, np_, P, M, K))
    print(f"sqp     Q-solve {ts_q*1e3:8.2f} ms | P-solve {ts_p*1e3:8.2f} ms")
    os.environ["ADAMIXTURE_SQP_WARP"] = "0"
    to_q, Qo = timeit(lambda: torch.ops.sqp_kernel.sqp_solve_q_cuda(fXtXq, nq, Q, v_kk, N, K))
    to_p, Po = timeit(lambda: torch.ops.sqp_kernel.sqp_solve_p_cuda(fXtXp, np_, P, M, K))
    os.environ.pop("ADAMIXTURE_SQP_WARP")
    print(f"sqp/thr Q-solve {to_q*1e3:8.2f} ms | P-solve {to_p*1e3:8.2f} ms | "
          f"max|diff| Q {(Qn - Qo).abs().max().item():.2e} P {(Pn - Po).abs().max().item():.2e}")
    torch.save({"Qn": Qn.cpu(), "Pn": Pn.cpu()}, os.path.expanduser("~/adx/res/micro_sqp.pt"))


if __name__ == "__main__":
    main()
