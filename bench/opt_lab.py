"""Optimizer lab: candidate solvers vs. BR-QN on the GPU from the same (cached) ALS start.

Usage: python bench/opt_lab.py --data sim.npz --k 5 --algos brqn anderson adamom
Each run reports solver time, iterations, sweeps, log-likelihood evaluations, the exact
(CPU, float64) final log-likelihood and the time at which the GPU log-likelihood first
reached BR-QN's final value.
"""
import argparse
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import adamixture  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

from adamixture.model import br_qn_gpu as brqn  # noqa: E402
from adamixture.model import fused_gpu  # noqa: E402
from adamixture.src import utils  # noqa: E402
from adamixture.src.adamixture import run_als, setup  # noqa: E402
from adamixture.src.utils_c import tools  # noqa: E402

log = logging.getLogger("opt_lab")


def sync():
    torch.cuda.synchronize()


def gpu_temp():
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except Exception:
        return None


def cool_down(limit):
    """Wait until the GPU is below `limit` C (protects the laptop, and keeps timings comparable)."""
    if not limit:
        return
    t = gpu_temp()
    while t is not None and t >= limit:
        time.sleep(3)
        t = gpu_temp()


class Ops:
    """SQP block sweeps and the log-likelihood on packed genotypes (fused kernels)."""

    def __init__(self, G, M, N, K, chunk):
        self.G, self.M, self.N, self.K, self.chunk = G, M, N, K, chunk
        dev = G.device
        f64 = torch.float64
        self.XtXq = torch.zeros((N, K, K), dtype=f64, device=dev)
        self.Xtzq = torch.zeros((N, K), dtype=f64, device=dev)
        self.XtXp = torch.zeros((M, K, K), dtype=f64, device=dev)
        self.Xtzp = torch.zeros((M, K), dtype=f64, device=dev)
        _, _, vt = torch.linalg.svd(torch.ones((1, K), dtype=f64), full_matrices=True)
        self.v_kk = vt.t().to(device=dev, dtype=f64).contiguous()
        self.n_sweep = 0
        self.n_ll = 0

    def sqp_q(self, P, Q):
        fused_gpu.q_grad_hess(self.G, P, Q, self.M, self.XtXq, self.Xtzq, self.chunk)
        self.Xtzq.neg_()
        return torch.ops.sqp_kernel.sqp_solve_q_cuda(self.XtXq, self.Xtzq, Q, self.v_kk, self.N, self.K)

    def sqp_p(self, P, Q):
        fused_gpu.p_grad_hess(self.G, P, Q, self.M, self.XtXp, self.Xtzp, self.chunk)
        self.Xtzp.neg_()
        return torch.ops.sqp_kernel.sqp_solve_p_cuda(self.XtXp, self.Xtzp, P, self.M, self.K)

    def sweep(self, P, Q):
        """One block-relaxation sweep: Q then P (as in BR-QN)."""
        self.n_sweep += 1
        Qn = self.sqp_q(P, Q)
        Pn = self.sqp_p(P, Qn)
        return Pn, Qn

    def ll(self, P, Q):
        self.n_ll += 1
        return fused_gpu.loglik(self.G, P, Q, self.M, self.chunk)

    # flat parameter vector x = [P.ravel(), Q.ravel()]
    def flat(self, P, Q):
        return torch.cat([P.reshape(-1), Q.reshape(-1)])

    def unflat(self, x):
        MK = self.M * self.K
        P = x[:MK].view(self.M, self.K).clone()
        Q = x[MK:].view(self.N, self.K).clone()
        brqn._mapPQ_gpu(P, Q)
        return P, Q


class Stopper:
    """BR-QN's stopping rule: |dLL| < tol, or `patience` iterations without beating the best by tol."""

    def __init__(self, tol=0.1, patience=3):
        self.tol, self.patience = tol, patience
        self.best = -float("inf")
        self.prev = -float("inf")
        self.wait = 0

    def update(self, ll):
        stop = False
        if self.best != -float("inf") and ll <= self.best + self.tol:
            self.wait += 1
        else:
            self.wait = 0
        if abs(ll - self.prev) < self.tol or self.wait >= self.patience:
            stop = True
        self.best = max(self.best, ll)
        self.prev = ll
        return stop


# ---------------------------------------------------------------- candidates
def run_brqn(ops, P, Q, max_iter, trace, tol=0.1, patience=3):
    """Reference: the library's BR-QN (2 sweeps + ZAL QN + 2-5 log-likelihoods per iteration)."""
    P, Q = brqn._optimize_original_gpu_once(ops.G, P.clone(), Q.clone(), max_iter, ops.K, ops.M, ops.N,
                                            tol, 3, patience, ops.G.device, ops.chunk, 64)
    return P, Q


def run_anderson(ops, P, Q, max_iter, trace, depth=4, safeguard=True, precond=None, beta2=0.9,
                 reg=1e-12):
    """Anderson acceleration (type II) of the sweep map, one sweep + one LL per iteration.
    precond: None (Euclidean least squares), "block" (P and Q blocks weighted equally),
    "adam" (residuals scaled by 1 / sqrt(EMA of squared residuals), per coordinate)."""
    x = ops.flat(P, Q)
    ll_x = ops.ll(P, Q)
    stop = Stopper()
    stop.update(ll_x)
    dF, dG = [], []
    f_prev = g_prev = None
    best = (ll_x, P, Q)
    MK = ops.M * ops.K
    v = torch.zeros_like(x)
    t = 0
    for it in range(max_iter):
        Pg, Qg = ops.sweep(P, Q)
        g = ops.flat(Pg, Qg)
        f = g - x
        t += 1
        if precond == "adam":
            v.mul_(beta2).addcmul_(f, f, value=1 - beta2)
        if f_prev is not None:
            dF.append(f - f_prev)
            dG.append(g - g_prev)
            if len(dF) > depth:
                dF.pop(0)
                dG.pop(0)
        f_prev, g_prev = f, g
        if dF:
            Fm = torch.stack(dF, 1)
            Gm = torch.stack(dG, 1)
            if precond == "adam":
                w = torch.rsqrt(v / (1 - beta2 ** t) + 1e-30).unsqueeze(1)
            elif precond == "block":
                w = torch.empty_like(x)
                w[:MK] = 1.0 / (f[:MK].norm() + 1e-300)
                w[MK:] = 1.0 / (f[MK:].norm() + 1e-300)
                w = w.unsqueeze(1)
            else:
                w = None
            Fw = Fm * w if w is not None else Fm
            fw = f * w.squeeze(1) if w is not None else f
            A = Fw.T @ Fw
            A = A + reg * A.diagonal().mean() * torch.eye(A.shape[0], device=x.device, dtype=x.dtype)
            gamma = torch.linalg.lstsq(A, (Fw.T @ fw).unsqueeze(1)).solution.squeeze(1)
            x_new = g - Gm @ gamma
            Pn, Qn = ops.unflat(x_new)
        else:
            Pn, Qn = Pg, Qg
        ll_n = ops.ll(Pn, Qn)
        if safeguard and dF and ll_n < ll_x:
            # extrapolation failed: fall back to the plain sweep, restart the history
            Pn, Qn = Pg, Qg
            ll_n = ops.ll(Pn, Qn)
            dF.clear()
            dG.clear()
            f_prev = g_prev = None
        P, Q, ll_x = Pn, Qn, ll_n
        x = ops.flat(P, Q)
        trace.append((time.time(), ll_x))
        if ll_x > best[0]:
            best = (ll_x, P, Q)
        if stop.update(ll_x):
            break
    return best[1], best[2]


def run_squarem(ops, P, Q, max_iter, trace):
    """SQUAREM (S3) on the sweep map with one stabilising sweep; LL-monotone safeguard."""
    ll_x = ops.ll(P, Q)
    stop = Stopper()
    stop.update(ll_x)
    best = (ll_x, P, Q)
    for it in range(max_iter):
        x0 = ops.flat(P, Q)
        P1, Q1 = ops.sweep(P, Q)
        x1 = ops.flat(P1, Q1)
        P2, Q2 = ops.sweep(P1, Q1)
        x2 = ops.flat(P2, Q2)
        r = x1 - x0
        v = (x2 - x1) - r
        alpha = -torch.sqrt((r @ r) / (v @ v)).item()
        alpha = min(alpha, -1.0)
        for _ in range(4):
            xa = x0 - 2 * alpha * r + alpha * alpha * v
            Pa, Qa = ops.unflat(xa)
            Pa, Qa = ops.sweep(Pa, Qa)
            ll_a = ops.ll(Pa, Qa)
            if ll_a >= ll_x or alpha == -1.0:
                break
            alpha = (alpha - 1.0) / 2.0
        if ll_a < ll_x:
            Pa, Qa = P2, Q2
            ll_a = ops.ll(Pa, Qa)
        P, Q, ll_x = Pa, Qa, ll_a
        trace.append((time.time(), ll_x))
        if ll_x > best[0]:
            best = (ll_x, P, Q)
        if stop.update(ll_x):
            break
    return best[1], best[2]


def run_adamom(ops, P, Q, max_iter, trace, beta1=0.7, beta2=0.9, kappa0=1.0, kappa_max=8.0, grow=1.5):
    """
    Adam-inspired momentum on the SQP sweep increments ("AdaMom"):
      r_t = S(x_t) - x_t,  m = EMA_b1(r), v = EMA_b2(r^2) (bias-corrected),
      x_{t+1} = proj(S(x_t) + kappa * (m^2 / v) * m)
    m^2 / v in [0, 1] is a per-coordinate signal-to-noise ratio: coordinates whose
    increments keep their sign are extrapolated, oscillating ones are not. kappa grows
    while the log-likelihood improves and is reset (with the moments) when it drops.
    """
    x = ops.flat(P, Q)
    ll_x = ops.ll(P, Q)
    stop = Stopper()
    stop.update(ll_x)
    m = torch.zeros_like(x)
    v = torch.zeros_like(x)
    t = 0
    kappa = kappa0
    best = (ll_x, P, Q)
    for it in range(max_iter):
        Pg, Qg = ops.sweep(P, Q)
        g = ops.flat(Pg, Qg)
        r = g - x
        t += 1
        m.mul_(beta1).add_(r, alpha=1 - beta1)
        v.mul_(beta2).addcmul_(r, r, value=1 - beta2)
        mh = m / (1 - beta1 ** t)
        vh = v / (1 - beta2 ** t)
        snr = mh * mh / (vh + 1e-300)
        x_new = g + kappa * snr * mh
        Pn, Qn = ops.unflat(x_new)
        ll_n = ops.ll(Pn, Qn)
        if ll_n < ll_x:
            Pn, Qn = Pg, Qg
            ll_n = ops.ll(Pn, Qn)
            m.zero_()
            v.zero_()
            t = 0
            kappa = kappa0
        else:
            kappa = min(kappa * grow, kappa_max)
        P, Q, ll_x = Pn, Qn, ll_n
        x = ops.flat(P, Q)
        trace.append((time.time(), ll_x))
        if ll_x > best[0]:
            best = (ll_x, P, Q)
        if stop.update(ll_x):
            break
    return best[1], best[2]


def run_nesterov(ops, P, Q, max_iter, trace, beta_max=0.9, schedule="nesterov", adam_b1=0.8):
    """
    Accelerated block relaxation: x_{t+1} = S(y_t), y_{t+1} = x_{t+1} + b_t (x_{t+1} - x_t),
    restarted (b back to 0) whenever the log-likelihood drops (O'Donoghue & Candes).
    schedule: "nesterov" (b_t = (k - 1) / (k + 2)), "ratio" (b_t from the residual ratio,
    b = r^2 for a contraction of rate r), or "adam" (heavy ball on the bias-corrected
    first moment of the increments, step = m_hat / (1 - adam_b1)).
    """
    x = ops.flat(P, Q)
    ll_x = ops.ll(P, Q)
    stop = Stopper()
    stop.update(ll_x)
    best = (ll_x, P, Q)
    y_P, y_Q = P, Q
    k = 0
    m = torch.zeros_like(x)
    nprev = None
    for it in range(max_iter):
        Pn, Qn = ops.sweep(y_P, y_Q)
        xn = ops.flat(Pn, Qn)
        ll_n = ops.ll(Pn, Qn)
        if ll_n < ll_x and k > 0:
            # restart from the last good point with a plain sweep
            Pn, Qn = ops.sweep(P, Q)
            xn = ops.flat(Pn, Qn)
            ll_n = ops.ll(Pn, Qn)
            k = 0
            m.zero_()
            nprev = None
        d = xn - x
        k += 1
        if schedule == "nesterov":
            b = min((k - 1) / (k + 2), beta_max)
            y = xn + b * d
        elif schedule == "ratio":
            nd = d.norm().item()
            r = min(nd / nprev, 0.99) if nprev else 0.0
            nprev = nd
            b = min(r * r / (1 + (1 - r * r) ** 0.5) ** 2 * 4, beta_max)  # Chebyshev-optimal momentum
            y = xn + b * d
        else:  # adam-style bias-corrected first moment
            m.mul_(adam_b1).add_(d, alpha=1 - adam_b1)
            mh = m / (1 - adam_b1 ** k)
            y = xn + min(beta_max, 1.0) * adam_b1 * mh
        P, Q, x, ll_x = Pn, Qn, xn, ll_n
        y_P, y_Q = ops.unflat(y)
        trace.append((time.time(), ll_x))
        if ll_x > best[0]:
            best = (ll_x, P, Q)
        if stop.update(ll_x):
            break
    return best[1], best[2]


def run_adaitken(ops, P, Q, max_iter, trace, beta=0.5, rho_max=0.95, kappa0=1.0, grow=1.25,
                 kappa_max=2.0, shrink=0.5, warmup=2):
    """
    Adam-style per-coordinate extrapolation ("AdaAitken"). Two EMAs per coordinate, like
    Adam's moments: c = EMA(f_t * f_{t-1}) and s = EMA(f_{t-1}^2) of the sweep increments
    f_t = S(x_t) - x_t. rho = clip(c / s, 0, rho_max) estimates the coordinate's linear
    contraction rate, and the remaining geometric tail f rho / (1 - rho) is added:
        x_{t+1} = proj(S(x_t) + kappa * f_t * rho / (1 - rho)).
    kappa grows on log-likelihood gains and shrinks (with a plain step) on losses.
    """
    x = ops.flat(P, Q)
    ll_x = ops.ll(P, Q)
    stop = Stopper()
    stop.update(ll_x)
    best = (ll_x, P, Q)
    c = torch.zeros_like(x)
    s = torch.zeros_like(x)
    f_prev = None
    kappa = kappa0
    n = 0
    for it in range(max_iter):
        Pg, Qg = ops.sweep(P, Q)
        g = ops.flat(Pg, Qg)
        f = g - x
        if f_prev is not None:
            c.mul_(beta).addcmul_(f, f_prev, value=1 - beta)
            s.mul_(beta).addcmul_(f_prev, f_prev, value=1 - beta)
            n += 1
        f_prev = f
        if n >= warmup:
            rho = (c / (s + 1e-300)).clamp_(0.0, rho_max)
            x_new = g + kappa * f * rho / (1 - rho)
            Pn, Qn = ops.unflat(x_new)
            ll_n = ops.ll(Pn, Qn)
            if ll_n < ll_x:
                Pn, Qn = Pg, Qg
                ll_n = ops.ll(Pn, Qn)
                kappa = max(kappa * shrink, 0.25)
            else:
                kappa = min(kappa * grow, kappa_max)
        else:
            Pn, Qn = Pg, Qg
            ll_n = ops.ll(Pn, Qn)
        P, Q, ll_x = Pn, Qn, ll_n
        x = ops.flat(P, Q)
        trace.append((time.time(), ll_x))
        if ll_x > best[0]:
            best = (ll_x, P, Q)
        if stop.update(ll_x):
            break
    return best[1], best[2]


def run_jump(ops, P, Q, max_iter, trace, period=2, kappa=0.6, grow=1.2, shrink=0.5, kappa_max=1.0,
             rho_max=0.99, ll_every=False, beta=0.0):
    """
    Slow-mode jumps: every `period` sweeps, extrapolate along the last increment d by the
    geometric tail of the slow mode, x = proj(S(x) + kappa * rho / (1 - rho) * d), where
    rho = <d_t, d_t-1> / |d_t-1|^2 is the contraction rate along it (optionally an EMA,
    beta > 0). kappa is a remembered step multiplier: grown on log-likelihood gains,
    halved (and the plain sweep kept) on losses. Only the jump points are checked unless
    ll_every.
    """
    x = ops.flat(P, Q)
    ll_x = ops.ll(P, Q)
    stop = Stopper()
    stop.update(ll_x)
    best = (ll_x, P, Q)
    d_prev = None
    since = 0
    rho_e = None
    for it in range(max_iter):
        Pg, Qg = ops.sweep(P, Q)
        g = ops.flat(Pg, Qg)
        d = g - x
        since += 1
        checked = False
        if d_prev is not None and since >= period:
            rho = ((d @ d_prev) / (d_prev @ d_prev)).item()
            rho = min(max(rho, 0.0), rho_max)
            rho_e = rho if (rho_e is None or beta == 0.0) else beta * rho_e + (1 - beta) * rho
            s = kappa * rho_e / (1 - rho_e)
            Py, Qy = ops.unflat(g + s * d)
            ll_y = ops.ll(Py, Qy)
            if ll_y > ll_x:
                P, Q, ll_x = Py, Qy, ll_y
                kappa = min(kappa * grow, kappa_max)
            else:
                P, Q = Pg, Qg
                ll_x = ops.ll(P, Q)
                kappa *= shrink
            since = 0
            d_prev = None
            checked = True
        else:
            P, Q = Pg, Qg
            d_prev = d
            if ll_every:
                ll_x = ops.ll(P, Q)
                checked = True
        x = ops.flat(P, Q)
        if checked:
            trace.append((time.time(), ll_x))
            if ll_x > best[0]:
                best = (ll_x, P, Q)
            if stop.update(ll_x):
                break
    return best[1], best[2]


def run_mjump(ops, P, Q, max_iter, trace, depth=3, kappa=1.0, grow=1.25, shrink=0.5, kappa_max=1.0,
              kappa_min=0.05, rho_max=0.995, reg=1e-10, period=2, reset=True, clip=True):
    """
    Multi-mode slow-mode jumps. Each iteration runs two sweeps x -> x1 -> x2 and stores the
    secant pair (u, v) = (x1 - x, x2 - x1), v ~ J u. With the last `depth` pairs U, V the
    sweep Jacobian on span(U) is R = (U'U)^-1 U'V; the geometric tail of the remaining
    increments, sum_k J^k v = J (I - J)^-1 v, is V (I - R)^-1 c with c = (U'U)^-1 U'v
    (eigenvalues of R clipped to [0, rho_max]). The jump x2 + kappa * tail is kept if it
    beats the log-likelihood of x, with kappa an adaptive (remembered) step multiplier;
    otherwise x2 is kept, kappa shrinks and the history restarts. depth=1 is run_jump.
    """
    x = ops.flat(P, Q)
    ll_x = ops.ll(P, Q)
    stop = Stopper()
    stop.update(ll_x)
    best = (ll_x, P, Q)
    Us, Vs = [], []
    for it in range(max_iter):
        P1, Q1 = ops.sweep(P, Q)
        x1 = ops.flat(P1, Q1)
        P2, Q2 = ops.sweep(P1, Q1)
        x2 = ops.flat(P2, Q2)
        for _ in range(period - 2):  # optional extra sweeps (pair = last two increments)
            x1 = x2
            P2, Q2 = ops.sweep(P2, Q2)
            x2 = ops.flat(P2, Q2)
        u, v = x1 - x, x2 - x1
        Us.append(u)
        Vs.append(v)
        if len(Us) > depth:
            Us.pop(0)
            Vs.pop(0)
        U = torch.stack(Us, 1)
        V = torch.stack(Vs, 1)
        # small (depth x depth) algebra on the host (numpy: no lazy LAPACK init)
        UV = torch.cat([U.T @ U, U.T @ V, (U.T @ v).unsqueeze(1)], 1).cpu().numpy()
        m = U.shape[1]
        A, B, b = UV[:, :m], UV[:, m:2 * m], UV[:, 2 * m]
        A = A + reg * np.trace(A) / m * np.eye(m)
        try:
            R = np.linalg.solve(A, B)
            c = np.linalg.solve(A, b)
            if clip:
                # clip the modes of R to a contraction in [0, rho_max]
                ev, W = np.linalg.eig(R)
                evr = np.clip(ev.real, 0.0, rho_max)
                tail_c = (W @ np.diag(1.0 / (1.0 - evr)) @ np.linalg.solve(W, c.astype(W.dtype))).real
            else:
                tail_c = np.linalg.solve(np.eye(m) - R, c)
        except np.linalg.LinAlgError:
            tail_c = np.zeros(m)
        tail = V @ torch.from_numpy(np.ascontiguousarray(tail_c)).to(V.device)
        Py, Qy = ops.unflat(x2 + kappa * tail)
        ll_y = ops.ll(Py, Qy)
        if ll_y > ll_x:
            P, Q, ll_x = Py, Qy, ll_y
            kappa = min(kappa * grow, kappa_max)
        else:
            P, Q = P2, Q2
            ll_x = ops.ll(P, Q)
            kappa = max(kappa * shrink, kappa_min)
            if reset:
                Us.clear()
                Vs.clear()
        x = ops.flat(P, Q)
        trace.append((time.time(), ll_x))
        if ll_x > best[0]:
            best = (ll_x, P, Q)
        if stop.update(ll_x):
            break
    return best[1], best[2]


def run_plain(ops, P, Q, max_iter, trace):
    """Unaccelerated block relaxation (one sweep + one LL per iteration)."""
    ll_x = ops.ll(P, Q)
    stop = Stopper()
    stop.update(ll_x)
    for it in range(max_iter):
        P, Q = ops.sweep(P, Q)
        ll_x = ops.ll(P, Q)
        trace.append((time.time(), ll_x))
        if stop.update(ll_x):
            break
    return P, Q




def run_sqpj(ops, P, Q, max_iter, trace, depth=1, tol=0.1, **kw):
    """Library implementation (adamixture.model.sqp_jump_gpu)."""
    from adamixture.model import sqp_jump_gpu
    return sqp_jump_gpu._optimize_jump_gpu_once(ops.G, P, Q, max_iter, ops.K, ops.M, ops.N, tol, depth, 3,
                                                ops.G.device, ops.chunk, 64, trace=trace, **kw)


ALGOS = {"sqpj": run_sqpj, "jump": run_jump, "mjump": run_mjump, "adaitken": run_adaitken, "nesterov": run_nesterov, "plain": run_plain,"brqn": run_brqn, "anderson": run_anderson, "squarem": run_squarem, "adamom": run_adamom}


def get_init(a, G, Gp_np, M, N, K):
    cache = os.path.splitext(a.data)[0] + f"_init_k{K}_s{a.seed}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        return z["P"], z["Q"]
    device_obj, tpb, f, U, S, V, G = setup(G, N, M, K, a.seed, 5, 1e-1, a.chunk_size, "gpu",
                                           original=True, init_original="svd")
    P0, Q0, _ = run_als(G, U, S, V, f, a.seed, M, N, K, 1000, 1e-4, 0.8, 3, device_obj, a.chunk_size, tpb)
    P0 = P0.detach().cpu().double().numpy() if torch.is_tensor(P0) else np.asarray(P0)
    Q0 = Q0.detach().cpu().double().numpy() if torch.is_tensor(Q0) else np.asarray(Q0)
    np.savez(cache, P=P0, Q=Q0)
    return P0, Q0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk_size", type=int, default=8192)
    ap.add_argument("--max_iter", type=int, default=1000)
    ap.add_argument("--algos", nargs="+", default=list(ALGOS))
    ap.add_argument("--json", default=None)
    ap.add_argument("--kw", default="{}", help="JSON kwargs for the candidate algorithms")
    ap.add_argument("--variants", default="[]", help='JSON list of [label, algo, kwargs]')
    ap.add_argument("--trace", action="store_true", help="print (time, ll - brqn final) per iteration")
    ap.add_argument("--repeat", type=int, default=1, help="runs per algorithm; the fastest time is reported")
    ap.add_argument("--cool",type=int, default=66, help="wait for GPU < this temperature (C) before each run; 0 = off")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    kw = json.loads(a.kw)

    d = np.load(a.data)
    Gp_np = np.ascontiguousarray(d["Gp"])
    M, N, K = int(d["M"]), Gp_np.shape[1], a.k
    dev = torch.device("cuda")
    G = torch.from_numpy(Gp_np.copy())
    P0, Q0 = get_init(a, G, Gp_np, M, N, K)
    from adamixture.src.compat import Device
    utils.load_extensions(Device("gpu"))
    G = G.to(dev)
    ops = Ops(G, M, N, K, a.chunk_size)
    P0t = torch.tensor(P0, device=dev, dtype=torch.float64)
    Q0t = torch.tensor(Q0, device=dev, dtype=torch.float64)

    # warm up kernels, time the building blocks
    for _ in range(2):
        ops.sweep(P0t, Q0t)
        ops.ll(P0t, Q0t)
    sync()
    t = time.time()
    for _ in range(5):
        ops.sweep(P0t, Q0t)
    sync()
    t_sw = (time.time() - t) / 5
    t = time.time()
    for _ in range(5):
        ops.ll(P0t, Q0t)
    sync()
    t_ll = (time.time() - t) / 5
    ll0 = tools.loglikelihood_packed(Gp_np.ctypes.data, M, N, np.ascontiguousarray(P0), np.ascontiguousarray(Q0))
    print(f"data {os.path.basename(a.data)} K={K}  init exact ll {ll0:.3f}  "
          f"sweep {t_sw * 1e3:.1f} ms  loglik {t_ll * 1e3:.1f} ms")
    specs = [(n, n, kw.get(n, {})) for n in a.algos] + [tuple(v) for v in json.loads(a.variants)]

    def run_one(name, args):
        cool_down(a.cool)
        for _ in range(4):  # bring the clocks back up after the idle cool-down
            ops.sweep(P0t, Q0t)
        sync()
        ops.n_sweep = ops.n_ll = 0
        trace = []
        sync()
        t0 = time.time()
        P, Q = ALGOS[name](ops, P0t, Q0t, a.max_iter, trace, **args)
        sync()
        return time.time() - t0, t0, trace, P, Q, ops.n_sweep, ops.n_ll

    # repeats are interleaved (A B C A B C ...) so thermal drift hits every algorithm alike
    runs = {i: [] for i in range(len(specs))}
    for rep in range(a.repeat):
        for i, (label, name, args) in enumerate(specs):
            runs[i].append(run_one(name, args))
    target = ref_ll = None
    for i, (label, name, args) in enumerate(specs):
        times = [r[0] for r in runs[i]]
        dt = float(np.min(times))
        _, t0, trace, P, Q, n_sweep, n_ll = runs[i][-1]
        Pn, Qn = P.cpu().double().numpy(), Q.cpu().double().numpy()
        ll = tools.loglikelihood_packed(Gp_np.ctypes.data, M, N, np.ascontiguousarray(Pn), np.ascontiguousarray(Qn))
        gpu_final = ops.ll(P, Q)
        if label == "brqn":
            target, ref_ll = gpu_final, ll
        tt = next((t - t0 for t, l in trace if target is not None and l >= target), None)
        dll = ll - ref_ll if (ref_ll is not None and label != "brqn") else None
        res = dict(label=label, algo=name, kw=args, data=os.path.basename(a.data), K=K, time=round(dt, 4),
                   times=[round(t, 4) for t in times], iters=len(trace) or None, sweeps=n_sweep, lls=n_ll,
                   ll=ll, d_ll_vs_brqn=dll, t_to_brqn=tt)
        print(f"{label:16s} {dt:7.3f} s (max {max(times):.3f})  iters {len(trace):4d}  "
              f"exact ll {ll:.3f}" + (f"  d {dll:+.3f}" if dll is not None else "")
              + (f"  t->brqn {tt:.3f}s" if tt is not None else ""))
        if a.trace and trace:
            print("    " + " ".join(f"{t - t0:.3f}:{l - target:+.1f}" if target is not None else f"{l:.1f}"
                                    for t, l in trace))
        if a.json:
            with open(a.json, "a") as fh:
                fh.write(json.dumps(res, default=float) + "\n")


if __name__ == "__main__":
    main()
