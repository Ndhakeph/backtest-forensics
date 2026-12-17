"""Adjusted close series: forward-causal versus the vendor's full-sample back adjustment."""

from __future__ import annotations

import math

from btforensics.data import Bars, CorporateAction
from btforensics.engine import adjustment_factors, forward_causal, full_sample_back
from btforensics.engine.fixtures import fixture_split


def _bars(closes: list[float]) -> Bars:
    c = tuple(closes)
    return Bars(
        open=c,
        high=tuple(x * 1.01 for x in c),
        low=tuple(x * 0.99 for x in c),
        close=c,
        volume=tuple(1e6 for _ in c),
    )


# A 1:2 split on bar 3 (raw price halves) and a Rs 1 dividend on bar 5.
CLOSES = [100.0, 102.0, 104.0, 52.0, 53.0, 50.0, 51.0]
SPLIT = CorporateAction("AAA", "split", ex_index=3, announce_index=1, value=2.0)
DIV = CorporateAction("AAA", "dividend", ex_index=5, announce_index=4, value=1.0)


def test_forward_causal_levels_equal_raw_before_first_action() -> None:
    adj = forward_causal(_bars(CLOSES), (SPLIT, DIV))
    assert adj[:3] == tuple(CLOSES[:3])


def test_forward_causal_is_continuous_through_split_and_dividend() -> None:
    adj = forward_causal(_bars(CLOSES), (SPLIT, DIV))
    assert math.isclose(adj[3] / adj[2], CLOSES[3] * 2.0 / CLOSES[2], rel_tol=1e-15)
    assert math.isclose(adj[5] / adj[4], (CLOSES[5] + 1.0) / CLOSES[4], rel_tol=1e-15)
    assert math.isclose(adj[6] / adj[5], CLOSES[6] / CLOSES[5], rel_tol=1e-15)


def test_full_sample_back_divides_pre_split_by_ratio() -> None:
    adj = full_sample_back(_bars(CLOSES), (SPLIT,))
    assert adj[:3] == tuple(c / 2.0 for c in CLOSES[:3])
    assert adj[3:] == tuple(CLOSES[3:])


def test_full_sample_back_dividend_factor_uses_close_before_ex() -> None:
    adj = full_sample_back(_bars(CLOSES), (DIV,))
    factor = 1.0 - 1.0 / CLOSES[4]
    assert adj[:5] == tuple(c * factor for c in CLOSES[:5])
    assert adj[5:] == tuple(CLOSES[5:])


def test_full_sample_back_ignores_dividend_beyond_the_data() -> None:
    late = CorporateAction("AAA", "dividend", ex_index=40, announce_index=2, value=1.0)
    assert full_sample_back(_bars(CLOSES), (late,)) == tuple(CLOSES)


def test_actions_on_bar_zero_never_adjust() -> None:
    first = CorporateAction("AAA", "split", ex_index=0, announce_index=0, value=2.0)
    assert forward_causal(_bars(CLOSES), (first,)) == tuple(CLOSES)
    assert full_sample_back(_bars(CLOSES), (first,)) == tuple(CLOSES)


def test_adjustment_factors_dispatch_on_method() -> None:
    bars = _bars(CLOSES)
    fwd = adjustment_factors(bars, (SPLIT,), "forward_causal")
    back = adjustment_factors(bars, (SPLIT,), "full_sample_back")
    assert fwd == (1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0)
    assert back == (0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0)


def test_adjust_tolerates_zero_and_nan_closes() -> None:
    closes = [100.0, 0.0, float("nan"), 0.0, 50.0]
    div = CorporateAction("AAA", "dividend", ex_index=3, announce_index=1, value=1.0)
    div2 = CorporateAction("AAA", "dividend", ex_index=2, announce_index=1, value=1.0)
    fwd = forward_causal(_bars(closes), (div,))
    back = full_sample_back(_bars(closes), (div2,))
    assert math.isnan(fwd[3]) and math.isnan(fwd[4])
    assert math.isnan(back[0]) and math.isnan(back[1])


def test_full_sample_back_differs_from_forward_causal_before_split() -> None:
    market = fixture_split()
    bars = market.bars_of("AAA")
    actions = tuple(a for a in market.actions if a.symbol == "AAA")
    fwd = forward_causal(bars, actions)
    back = full_sample_back(bars, actions)
    assert bars.close[0] == 120.0
    assert fwd[:150] == bars.close[:150]
    assert all(b < 50.0 for b in back[:145])  # below the strategy's Rs 50 filter (R6)
    assert all(f != b for f, b in zip(fwd[:150], back[:150], strict=True))
