"""Exact binomial confidence intervals and incomplete beta utilities.

Implements the regularized incomplete beta function, its inverse, exact
two-sided Clopper-Pearson confidence intervals, and multi-sample detection
probability bounds using only the Python standard library.

References:
    Clopper, C. J., and Pearson, E. S. (1934). The use of confidence or
    fiducial limits illustrated in the case of the binomial.
    Biometrika, 26(4):404-413.
"""

from __future__ import annotations

import math

__all__ = [
    "beta_ppf",
    "betainc_regularized",
    "clopper_pearson",
    "detection_bound",
]

_MAX_CF_ITER = 200
_CF_EPS = 3.0e-15
_FPMIN = 1.0e-300
_PPF_TOL = 1.0e-12
_PPF_MAX_ITER = 200


def _validate_beta_params(a: float, b: float) -> None:
    if math.isnan(a) or math.isinf(a) or a <= 0.0:
        raise ValueError(f"a must be finite and positive, got {a}")
    if math.isnan(b) or math.isinf(b) or b <= 0.0:
        raise ValueError(f"b must be finite and positive, got {b}")


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate the continued fraction for I_x(a, b) via modified Lentz's method.

    Follows the Numerical Recipes ``betacf`` algorithm.
    """
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d

    for m in range(1, _MAX_CF_ITER + 1):
        m2 = 2 * m
        # Even step of the recurrence.
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c

        # Odd step of the recurrence.
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _CF_EPS:
            return h

    return h


def betainc_regularized(a: float, b: float, x: float) -> float:
    """Compute the regularized incomplete beta function I_x(a, b).

    Uses ``math.lgamma`` for the log-beta prefactor and the modified Lentz
    continued fraction (Numerical Recipes ``betacf``), applying the symmetry
    relation ``I_x(a, b) = 1 - I_{1-x}(b, a)`` when ``x > (a + 1) / (a + b + 2)``.

    Args:
        a: First positive shape parameter.
        b: Second positive shape parameter.
        x: Evaluation point in ``[0, 1]``.

    Returns:
        Value of ``I_x(a, b)`` in ``[0, 1]``.

    Raises:
        ValueError: If ``a <= 0``, ``b <= 0``, or ``x`` is outside ``[0, 1]``.
    """
    _validate_beta_params(a, b)
    if math.isnan(x) or x < 0.0 or x > 1.0:
        raise ValueError(f"x must be in [0, 1], got {x}")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0

    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)

    if x > (a + 1.0) / (a + b + 2.0):
        result = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    else:
        result = bt * _betacf(a, b, x) / a

    return min(1.0, max(0.0, result))


def beta_ppf(q: float, a: float, b: float) -> float:
    """Compute the quantile (inverse CDF) of the Beta(a, b) distribution.

    Inverts ``betainc_regularized(a, b, x) = q`` by bisection on ``[0, 1]`` to
    an absolute bracket width of ``1e-12`` (at most 200 iterations).

    Args:
        q: Cumulative probability in ``[0, 1]``.
        a: First positive shape parameter.
        b: Second positive shape parameter.

    Returns:
        Value ``x`` in ``[0, 1]`` satisfying ``I_x(a, b) == q``.

    Raises:
        ValueError: If ``a <= 0``, ``b <= 0``, or ``q`` is outside ``[0, 1]``.
    """
    _validate_beta_params(a, b)
    if math.isnan(q) or q < 0.0 or q > 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    if q == 0.0:
        return 0.0
    if q == 1.0:
        return 1.0

    lo = 0.0
    hi = 1.0
    for _ in range(_PPF_MAX_ITER):
        mid = 0.5 * (lo + hi)
        if hi - lo <= _PPF_TOL or mid in (lo, hi):
            return mid
        if betainc_regularized(a, b, mid) < q:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Compute the exact two-sided Clopper-Pearson binomial confidence interval.

    Implements the exact confidence limits of Clopper and Pearson (1934),
    Biometrika 26(4):404-413:

    - ``lower = 0.0`` if ``k == 0`` else ``beta_ppf(alpha / 2, k, n - k + 1)``
    - ``upper = 1.0`` if ``k == n`` else ``beta_ppf(1 - alpha / 2, k + 1, n - k)``

    Args:
        k: Number of observed successes, with ``0 <= k <= n``.
        n: Total number of Bernoulli trials, with ``n > 0``.
        alpha: Significance level in ``(0, 1)`` (default ``0.05`` for a 95% CI).

    Returns:
        Tuple ``(lower, upper)`` giving the exact two-sided ``(1 - alpha)`` CI.

    Raises:
        ValueError: If ``n <= 0``, ``k < 0``, ``k > n``, or ``alpha`` is not
            strictly inside ``(0, 1)``.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must be in [0, {n}], got {k}")
    if math.isnan(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    lower = 0.0 if k == 0 else beta_ppf(alpha / 2.0, float(k), float(n - k + 1))
    upper = 1.0 if k == n else beta_ppf(1.0 - alpha / 2.0, float(k + 1), float(n - k))
    return (lower, upper)


def detection_bound(p_lower: float, r: int) -> float:
    """Compute the lower bound on detecting at least one anomaly across r draws.

    Returns ``1 - (1 - p_lower) ** r``.

    This bound is valid only when cut points are drawn iid uniform and
    ``p_lower`` is a lower confidence bound on the per-sample detection
    probability estimated from separate samples (for example, via the exact
    Clopper-Pearson interval of Clopper and Pearson (1934),
    Biometrika 26(4):404-413).

    Args:
        p_lower: Lower confidence bound on per-sample detection probability
            in ``[0, 1]``.
        r: Non-negative number of independent draws.

    Returns:
        Lower bound on the probability of at least one detection in ``r`` draws.

    Raises:
        ValueError: If ``p_lower`` is outside ``[0, 1]`` or ``r < 0``.
    """
    if math.isnan(p_lower) or p_lower < 0.0 or p_lower > 1.0:
        raise ValueError(f"p_lower must be in [0, 1], got {p_lower}")
    if r < 0:
        raise ValueError(f"r must be non-negative, got {r}")

    return 1.0 - (1.0 - p_lower) ** r
