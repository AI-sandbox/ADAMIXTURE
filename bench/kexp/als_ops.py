"""Time the pieces of one GPU ALS iteration (float64 vs float32, op by op).

Usage: python bench/kexp/als_ops.py M N K [L]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch  # noqa: E402

from adamixture.src import utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402


def t(name, fn, reps=50):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    print(f"  {name:34s} {(time.perf_counter() - t0) / reps * 1e3:8.3f} ms")


def main():
    utils.load_extensions(Device("gpu"))
    dev = torch.device("cuda")
    M, N, K = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    L = int(sys.argv[4]) if len(sys.argv) > 4 else K
    bvls = torch.ops.bvls_kernel.batch_bvls_bpp_cuda
    for dt in (torch.float64, torch.float32):
        g = torch.Generator(device=dev).manual_seed(0)
        Z = torch.randn((M, L), generator=g, device=dev, dtype=dt)
        V = torch.randn((N, L), generator=g, device=dev, dtype=dt)
        f = torch.rand(M, generator=g, device=dev, dtype=dt)
        Q = torch.rand((N, K), generator=g, device=dev, dtype=dt)
        Q = Q / Q.sum(1, keepdim=True)
        P = torch.rand((M, K), generator=g, device=dev, dtype=dt)
        w2 = torch.rand(M, generator=g, device=dev, dtype=dt)
        Zw = (Z * w2[:, None]).T
        fw = (f * w2).reshape(1, -1)
        print(f"{dt}, M={M} N={N} K={K} L={L}")
        t("V.T @ Q   (L x K)", lambda: V.T @ Q)
        VQ = V.T @ Q
        t("Z @ VQ    (M x K)", lambda: Z @ VQ)
        t("outer(f, Q.sum(0))", lambda: torch.outer(f, Q.sum(0)))
        t("P target total", lambda: 0.5 * (Z @ (V.T @ Q)) + torch.outer(f, Q.sum(0)))
        t("Zw @ P    (L x K)", lambda: Zw @ P)
        ZP = Zw @ P
        t("V @ ZP    (N x K)", lambda: V @ ZP)
        t("fw @ P", lambda: fw @ P)
        t("Q target total", lambda: 0.5 * (V @ (Zw @ P)) + (fw @ P))
        t("P.T @ (w2 * P)", lambda: P.T @ (w2[:, None] * P))
        if dt == torch.float64:
            def tmm(X, Y, c=64):
                """X.T @ Y for tall X, Y as c batched partial sums."""
                r = X.shape[0] // c * c
                out = torch.bmm(X[:r].view(c, -1, X.shape[1]).transpose(1, 2),
                                Y[:r].view(c, -1, Y.shape[1])).sum(0)
                if r < X.shape[0]:
                    out += X[r:].T @ Y[r:]
                return out
            for c in (16, 64, 256):
                t(f"tmm(Zw.T, P) c={c}", lambda: tmm(Zw.T, P, c))
            ref = Zw @ P
            print("    tmm rel err", ((tmm(Zw.T, P) - ref).abs().max() / ref.abs().max()).item())
            t("tmm(V, Q) c=64", lambda: tmm(V, Q))
            wP = w2[:, None] * P
            t("tmm(P, w2 P) c=64", lambda: tmm(P, wP))
            t("(VQ.T @ Z.T).T", lambda: (VQ.T @ Z.T).T)
            t("addcmul loop over L", lambda: sum(Z[:, l:l + 1] * VQ[l] for l in range(L)))
            A_q = Q.T @ Q
            B_p = 0.5 * (Z @ (V.T @ Q)) + torch.outer(f, Q.sum(0))
            A_p = P.T @ (w2[:, None] * P)
            B_q = 0.5 * (V @ (Zw @ P)) + (fw @ P)
            t("bvls P (M rows)", lambda: bvls(A_q, B_p, 0.0, 1.0))
            t("  linalg_inv_ex(A)", lambda: torch.linalg.inv_ex(A_q))
            Ai = torch.linalg.inv_ex(A_q)[0]
            t("  B @ Ainv.T (M x K)", lambda: (B_p @ Ai.T).contiguous())
            t("bvls Q (N rows)", lambda: bvls(A_p, B_q, 0.0, 1.0))


if __name__ == "__main__":
    main()
