"""Adjusted prices from raw bars plus corporate actions, two ways.

Both methods return a factor per bar; adjusted close = raw close x factor, and the same
factor gives the adjusted open that mutant X3 fills on.

- ``forward_causal``: the factor at t uses only actions with ex_index <= t. It is 1.0
  before the first action, so levels equal raw prices there exactly.
- ``full_sample_back``: the vendor convention. The factor at t multiplies, over every
  action with ex_index > t, 1 / ratio for a split and 1 - amount / close[ex - 1] for a
  dividend. It reads future actions; that is mutant T5.

Callers pass the actions of one symbol. Corrupt prices give NaN factors, never an error.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from btforensics.data import Bars, CorporateAction

Adjustment = Literal["forward_causal", "full_sample_back"]


def _ratio(num: float, den: float) -> float:
    """``num / den``, or NaN when the denominator is zero or either side is not finite."""
    if den == 0 or not (math.isfinite(num) and math.isfinite(den)):
        return math.nan
    return num / den


def _forward_factors(bars: Bars, actions: Sequence[CorporateAction]) -> tuple[float, ...]:
    close = bars.close
    factors = [1.0] * len(close)
    for t in range(1, len(close)):
        f = factors[t - 1]
        for action in actions:
            if action.ex_index != t:
                continue
            if action.kind == "split":
                f *= action.value
            else:
                f *= _ratio(close[t] + action.value, close[t])
        factors[t] = f
    return tuple(factors)


def _back_factors(bars: Bars, actions: Sequence[CorporateAction]) -> tuple[float, ...]:
    close = bars.close
    n = len(close)
    factors = [1.0] * n
    for action in actions:
        ex = action.ex_index
        if ex <= 0 or (action.kind == "dividend" and ex > n):
            continue  # nothing before bar 0; no close before an ex-date beyond the data
        if action.kind == "split":
            g = _ratio(1.0, action.value)
        else:
            g = 1.0 - _ratio(action.value, close[ex - 1])
        for t in range(min(ex, n)):
            factors[t] *= g
    return tuple(factors)


def adjustment_factors(
    bars: Bars, actions: Sequence[CorporateAction], method: Adjustment
) -> tuple[float, ...]:
    """Per-bar multipliers that turn raw prices into adjusted prices under ``method``."""
    if method == "forward_causal":
        return _forward_factors(bars, actions)
    return _back_factors(bars, actions)


def forward_causal(bars: Bars, actions: Sequence[CorporateAction]) -> tuple[float, ...]:
    """Adjusted close built forward from bar 0, using only actions already ex."""
    factors = _forward_factors(bars, actions)
    return tuple(c * f for c, f in zip(bars.close, factors, strict=True))


def full_sample_back(bars: Bars, actions: Sequence[CorporateAction]) -> tuple[float, ...]:
    """Adjusted close as a vendor publishes it: the past divided by future factors."""
    factors = _back_factors(bars, actions)
    return tuple(c * f for c, f in zip(bars.close, factors, strict=True))
