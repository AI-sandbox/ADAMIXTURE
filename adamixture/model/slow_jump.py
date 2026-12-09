"""
Adaptive slow-mode jumps for SQP block relaxation ("sqpjump"), shared by the CPU and GPU solvers.

Each iteration runs the same two SQP block sweeps as BR-QN, x -> x1 -> x2, and stores the
secant pair (u, v) = (x1 - x, x2 - x1), v ~ J u, where J is the Jacobian of one sweep. The
iterates converge linearly along a few slow modes of J (successive increments are almost
parallel), so the remaining increments form a geometric tail. With the last `depth` pairs
(columns of U, V), J restricted to span(U) is R = (U'U)^-1 U'V and v = U c with
c = (U'U)^-1 U'v. Along a mode with rate lam the rest of the run would add
lam / (1 - lam) times the current increment, so the tail is V g(R) c with
g(lam) = 1 / (1 - lam) (V c = J v), the rates clipped to [-rho_max, rho_max] so the jump never
extrapolates along an expanding mode. The jump

    y = proj(x2 + kappa * V g(R) c)

is kept when it gains more than tol over the current point. Otherwise the plain double
sweep x2 is evaluated too and the better of the two is kept. kappa is an adaptive,
remembered step multiplier in the spirit of Adam's per-run step size: it grows after each
clear gain (up to kappa_max) and shrinks otherwise. Unlike BR-QN, which always evaluates the
log-likelihood of x2 and backtracks up to four times, a successful jump costs a single
log-likelihood evaluation, and an unsuccessful one two.

For depth = 1 (the default) this is y = x2 + kappa * rho_c / (1 - rho_c) * v with
rho = <u, v> / <u, u>, the contraction rate along the slowest mode, and rho_c its clipped value.
"""
import numpy as np

# The jump iterations cost about one log-likelihood evaluation each (BR-QN: two to five) and
# gain less per iteration in the slow tail, so a BR-QN-style "stop when an iteration gains
# less than tol" fires early. Scaling tol by this factor makes sqpjump stop at or above
# BR-QN's final log-likelihood on the benchmark sets (see bench/RESULTS.md).
TOL_SCALE = 0.3
DEFAULT_DEPTH = 1


def _mode_gain(lam: np.ndarray, rho_max: float) -> np.ndarray:
    """
    Per-mode multiplier g(lam) of the tail V g(R) c.

    Unclipped, g(lam) = 1 / (1 - lam), so the step along the mode is lam / (1 - lam) increments
    (negative for an oscillating mode). The rate is clipped to [-rho_max, rho_max] first and
    the gain rescaled so the step is lam_c / (1 - lam_c): expanding or barely contracting
    modes jump at most rho_max / (1 - rho_max) increments.
    """
    lam = np.asarray(lam, dtype=np.float64)
    lam_c = np.clip(lam, -rho_max, rho_max)
    out = 1.0 / (1.0 - lam_c)
    big = np.abs(lam) > 1e-12
    out[big] *= lam_c[big] / lam[big]
    return out


def jump_coefficients(UtW: np.ndarray, n: int, depth: int, col: int, rho_max: float,
                      reg: float = 1e-10) -> np.ndarray:
    """
    Description:
    Coefficients t of the slow-mode tail V t from the Gram products of the secant history.

    Args:
        UtW (np.ndarray): U' [U | V] for the `n` stored pairs, shape (n, 2 * depth); the U
            block is columns [0, n), the V block columns [depth, depth + n).
        n (int): Number of stored pairs.
        depth (int): History depth (offset of the V block).
        col (int): Column of the newest pair (its v is the increment to extrapolate).
        rho_max (float): Largest contraction rate allowed for a mode.
        reg (float): Relative Tikhonov regularisation of U'U.

    Returns:
        np.ndarray: Tail coefficients (n,), zeros if the system is degenerate.
    """
    A = UtW[:, :n]
    B = UtW[:, depth:depth + n]
    b = UtW[:, depth + col]
    A = A + reg * max(np.trace(A) / n, 1e-300) * np.eye(n)
    try:
        R = np.linalg.solve(A, B)
        c = np.linalg.solve(A, b)
        if n == 1:
            t = c * _mode_gain(np.array([R[0, 0]]), rho_max)
        else:
            ev, W = np.linalg.eig(R)
            t = (W @ (_mode_gain(ev.real, rho_max) * np.linalg.solve(W, c.astype(W.dtype)))).real
    except np.linalg.LinAlgError:
        return np.zeros(n)
    if not np.all(np.isfinite(t)):
        return np.zeros(n)
    return t

