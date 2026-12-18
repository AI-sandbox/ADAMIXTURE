"""
Adaptive momentum for SQP block relaxation ("sqpmom"), shared by the CPU and GPU solvers.

One iteration is one SQP block sweep (Q given P, then P given the new Q): two passes over the
genotypes and one log-likelihood, against four passes for the double sweep of brqn. The sweep is
taken from a momentum look-ahead

    y = proj(x + beta * (x - x_prev)),

and kept only if it raises the log-likelihood; otherwise the sweep is redone from x and the
momentum restarts (O'Donoghue and Candes, 2015). The momentum coefficient follows the measured
contraction of consecutive steps d_t = x_{t+1} - x_t:

    beta_{t+1} = clip(<d_t, d_{t-1}> / <d_{t-1}, d_{t-1}>, 0, beta_max),

so it grows along a slowly converging direction (consecutive steps aligned, ratio near 1) and
drops to 0 when steps oscillate or after a restart.
"""
BETA_MAX = 0.95
# A single sweep gains about half of a brqn iteration, so a step below the brqn tolerance is
# weaker evidence of convergence than it is for brqn: sqpmom stops at |dLL| < tol * TOL_SCALE
# (as sqpjump does). In the benchmarks this beat requiring several small steps in a row.
TOL_SCALE = 0.3
# Iterations in a row with |dLL| < tol * TOL_SCALE required to stop.
STOP_STREAK = 1


def next_beta(num: float, den: float, beta_max: float = BETA_MAX) -> float:
    """
    Description:
    Momentum coefficient from the inner products of the last two steps.

    Args:
        num (float): <d_t, d_{t-1}>.
        den (float): <d_{t-1}, d_{t-1}>.
        beta_max (float): Upper clip.

    Returns:
        float: beta in [0, beta_max]; 0 when the previous step is zero.
    """
    if not den > 0.0:
        return 0.0
    return min(max(num / den, 0.0), beta_max)
