"""Exact binomial intervals and the multi-draw detection bound, in the standard library.

The Clopper-Pearson limits are the success probabilities at which the observed count sits
exactly at the alpha/2 tail of a binomial. A binomial tail only grows as p grows, so each
limit is found by bisection on p, with the tail summed term by term from ``math.comb``.

Reference: Clopper, C. J., and Pearson, E. S. (1934). The use of confidence or fiducial
limits illustrated in the case of the binomial. Biometrika, 26(4):404-413.
"""

from __future__ import annotations

import math

__all__ = ["clopper_pearson", "detection_bound"]

_BISECTIONS = 60  # halves [0, 1] to a width of 2**-60, below double precision near 1


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """The exact two-sided (1 - alpha) interval on a success rate after k of n successes.

    lower solves P(X >= k) = alpha/2 and upper solves P(X >= k+1) = 1 - alpha/2 (the same
    as P(X <= k) = alpha/2), for X ~ Binomial(n, p); lower is 0 when k = 0, upper 1 when
    k = n. Terms are summed in log space, so n in the thousands does not overflow.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must be in [0, {n}], got {k}")
    if math.isnan(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    log_comb = [math.log(math.comb(n, i)) for i in range(n + 1)]

    def upper_tail(p: float, j: int) -> float:  # P(X >= j) for 0 < p < 1
        lp, lq = math.log(p), math.log1p(-p)
        return math.fsum(math.exp(log_comb[i] + i * lp + (n - i) * lq) for i in range(j, n + 1))

    def solve(j: int, target: float) -> float:  # the p at which P(X >= j) reaches target
        lo, hi = 0.0, 1.0
        for _ in range(_BISECTIONS):
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                break
            lo, hi = (mid, hi) if upper_tail(mid, j) < target else (lo, mid)
        return 0.5 * (lo + hi)

    lower = 0.0 if k == 0 else solve(k, alpha / 2.0)
    upper = 1.0 if k == n else solve(k + 1, 1.0 - alpha / 2.0)
    return (lower, upper)


def detection_bound(p_lower: float, r: int) -> float:
    """Lower bound on detecting at least once in r draws: ``1 - (1 - p_lower) ** r``.

    Valid only when cut points are drawn iid uniform and ``p_lower`` is a lower confidence
    bound on the per-draw detection probability (for example the Clopper-Pearson lower
    limit) estimated from separate draws.
    """
    if math.isnan(p_lower) or p_lower < 0.0 or p_lower > 1.0:
        raise ValueError(f"p_lower must be in [0, 1], got {p_lower}")
    if r < 0:
        raise ValueError(f"r must be non-negative, got {r}")
    return 1.0 - (1.0 - p_lower) ** r


def miss_probability(share: float, draws: int) -> float:
    """Chance that ``draws`` independent draws all miss a leak visible on ``share`` of them.

    This is what a sampled probe leaves open on its own: at 32 draws a leak that shows on 1%
    of bars escapes it about 72% of the time, and one that shows on 10% of bars about 3%.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share={share} must be in [0, 1]")
    if draws < 0:
        raise ValueError(f"draws={draws} must be non-negative")
    return float((1.0 - share) ** draws)
