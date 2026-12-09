"""Structure of the slow mode of plain block relaxation (Q then P SQP sweeps)."""
import sys

sys.path.insert(0, "bench")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from opt_lab import Ops  # noqa: E402

import adamixture  # noqa: E402,F401
from adamixture.src import utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402

data, K = sys.argv[1], int(sys.argv[2])
d = np.load(data)
Gp = np.ascontiguousarray(d["Gp"])
M, N = int(d["M"]), Gp.shape[1]
z = np.load(data.replace(".npz", f"_init_k{K}_s42.npz"))
utils.load_extensions(Device("gpu"))
dev = torch.device("cuda")
ops = Ops(torch.from_numpy(Gp).to(dev), M, N, K, 8192)
P = torch.tensor(z["P"], device=dev)
Q = torch.tensor(z["Q"], device=dev)
xs = []
for t in range(40):
    xs.append(ops.flat(P, Q))
    P, Q = ops.sweep(P, Q)
xs.append(ops.flat(P, Q))
MK = M * K
D = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
for t in (5, 10, 20, 30, 38):
    a, b = D[t], D[t + 1]
    cos = (a @ b / a.norm() / b.norm()).item()
    ratio = (b.norm() / a.norm()).item()
    fq = (a[MK:].norm() ** 2 / (a.norm() ** 2)).item()
    # K x K mixing family: dQ = Q A, dP = -P A^T (first order of Q T, P T^-T)
    dQ = a[MK:].view(N, K)
    dP = a[:MK].view(M, K)
    A = torch.linalg.lstsq(Q, dQ).solution
    expl_q = 1 - ((dQ - Q @ A).norm() ** 2 / dQ.norm() ** 2).item()
    expl_p = 1 - ((dP + P @ A.T).norm() ** 2 / dP.norm() ** 2).item()
    # best P fit in the same family with its own A (does the P step follow a mixing at all?)
    B = torch.linalg.lstsq(P, dP).solution
    expl_p2 = 1 - ((dP - P @ B).norm() ** 2 / dP.norm() ** 2).item()
    print(f"t={t:2d} |d|={a.norm().item():.2e} ratio={ratio:.3f} cos(d_t,d_t+1)={cos:+.3f} "
          f"Q-share={fq:.3f} mix-expl Q={expl_q:.3f} P(-A^T)={expl_p:.3f} P(own B)={expl_p2:.3f}")
# rank of the late steps
Dm = torch.stack(D[20:40], 1)
s = torch.linalg.svdvals(Dm)
print("singular values of steps 20..39 (normalised):", np.round((s / s[0]).cpu().numpy()[:8], 4))

# 1-D scans along the slow direction from late iterates (linear and multiplicative mixing forms)
import adamixture.model.br_qn_gpu as brqn  # noqa: E402
for t0 in (4, 10):
    x0, g = xs[t0], xs[t0 + 1]
    dd = g - x0
    Pg, Qg = g[:MK].view(M, K), g[MK:].view(N, K)
    A = torch.linalg.lstsq(Qg, dd[MK:].view(N, K)).solution
    base = ops.ll(Pg, Qg)
    rho = (D[t0] @ D[t0 - 1] / (D[t0 - 1] @ D[t0 - 1])).item()
    lin, mul = [], []
    for s in (1, 2, 5, 10, 20, 40, 80):
        Pl, Ql = ops.unflat(g + s * dd)
        lin.append(ops.ll(Pl, Ql) - base)
        T = torch.linalg.matrix_exp(s * A)
        Pm, Qm = (Pg @ torch.linalg.inv(T).T).contiguous(), (Qg @ T).contiguous()
        brqn._mapPQ_gpu(Pm, Qm)
        mul.append(ops.ll(Pm, Qm) - base)
    print(f"from sweep {t0 + 1}: rho={rho:.3f} (geometric tail s={rho / (1 - rho):.1f}); LL gain over S(x):")
    print("   s      :", "  ".join(f"{s:7d}" for s in (1, 2, 5, 10, 20, 40, 80)))
    print("   linear :", "  ".join(f"{v:+7.1f}" for v in lin))
    print("   mixing :", "  ".join(f"{v:+7.1f}" for v in mul))
