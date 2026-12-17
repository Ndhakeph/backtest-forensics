"""The certificate: every catalogue defect fails through the probes that should see it."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from functools import cache

import pytest

from btforensics.data import FIELDS, Market
from btforensics.data.synthetic import with_step_rate
from btforensics.engine import (
    Backtest,
    ExecutionConfig,
    RunRecord,
    ZMeanReversion,
    make_backtest,
)
from btforensics.engine.fixtures import (
    STOPS_CONFIG,
    fixture_gbm,
    fixture_rate,
    fixture_regime,
    fixture_split,
    fixture_stops,
)
from btforensics.integrity import Certificate, certify

R_TABLE = 16
FIXTURES = {
    "gbm": fixture_gbm,
    "regime": fixture_regime,
    "rate": fixture_rate,
    "split": fixture_split,
    "stops": fixture_stops,
}
STOPS = (("stop_pct", 0.03), ("target_pct", 0.06))

# id, config fields, fixture, initial cash, expected failing probes
CASES: tuple[tuple[str, tuple[tuple[str, object], ...], str, float, frozenset[str]], ...] = (
    ("T1", (("signal_shift", -1),), "gbm", 1e6, frozenset({"F-future", "F-truncate"})),
    ("T2", (("window", "centred"),), "gbm", 1e6, frozenset({"F-future", "F-truncate"})),
    ("T3", (("zscore", "full_sample"),), "gbm", 1e6, frozenset({"F-future", "F-truncate"})),
    ("T4", (("fill_timing", "same_open"),), "gbm", 1e6, frozenset({"F-samebar"})),
    ("X4", (("fill_timing", "same_close"),), "gbm", 1e6, frozenset({"F-samebar"})),
    ("X2", (("fill_price", "bar_best"),), "gbm", 1e6, frozenset({"F-samebar", "L6-adverse"})),
    (
        "T5",
        (("adjustment", "full_sample_back"),),
        "split",
        1e6,
        frozenset({"F-actions", "F-truncate"}),
    ),
    ("T6", (("rf_from", "auction_date"),), "rate", 1e6, frozenset({"F-aux", "M-recompute"})),
    ("L1", (("debit_fees", False),), "gbm", 1e6, frozenset({"L1-cash"})),
    ("L2", (("slippage_sign_bug", True),), "gbm", 1e6, frozenset({"L6-adverse"})),
    ("L3", (("size_with_costs", False),), "gbm", 1e6, frozenset({"L3-solvency"})),
    (
        "L4",
        (("size_with_costs", False), ("clamp_cash_at_zero", True)),
        "gbm",
        1e6,
        frozenset({"L1-cash"}),
    ),
    ("L5", (("position_from_ordered_qty", True),), "gbm", 1e6, frozenset({"L5-position"})),
    ("X1", (*STOPS, ("stop_fill", "at_stop")), "stops", 1e6, frozenset({"L4-range"})),
    ("X3", (("fill_series", "adjusted"),), "split", 1e6, frozenset({"L4-range"})),
    ("X5", (("cap_volume", "same_bar"),), "gbm", 5e9, frozenset({"F-samebar"})),
    ("M1", (("ann_factor", 365.0),), "gbm", 1e6, frozenset({"M-recompute"})),
    ("M2", (("sharpe_on_excess", False),), "rate", 1e6, frozenset({"M-recompute"})),
)

# Where the measured failing set differs from the stated one, and why. Each extra probe is
# a true positive: the decision reads a print at or after the instant it executes at, and
# a causal engine with the same timing passes the same probe (see the lagged control below).
MEASURED: dict[str, tuple[frozenset[str], str]] = {
    "T1": (
        frozenset({"F-future", "F-truncate", "F-samebar"}),
        "the decision at t-1 executes at (t, 09:15) and its return reads close[t]",
    ),
    "T2": (
        frozenset({"F-future", "F-truncate", "F-samebar"}),
        "a centred window at t-1 reads close[t] and beyond, all printing after (t, 09:15)",
    ),
    "T3": (
        frozenset({"F-future", "F-truncate", "F-samebar"}),
        "a full-sample z-score reads every close, so a same-bar move can flip a decision",
    ),
    "T4": (
        frozenset({"F-future", "F-samebar"}),
        "a same-open decision at c+1 executes at theta = (c+1, 09:15) yet reads close[c+1]",
    ),
}


def measured(case_id: str, stated: frozenset[str]) -> frozenset[str]:
    return MEASURED[case_id][0] if case_id in MEASURED else stated


@cache
def cert(
    fields: tuple[tuple[str, object], ...], fixture: str, cash: float, r: int, seed: int = 0
) -> Certificate:
    cfg = ExecutionConfig(**dict(fields))  # type: ignore[arg-type]
    backtest = make_backtest(ZMeanReversion(), cfg, initial_cash=cash)
    return certify(backtest, FIXTURES[fixture](), r=r, seed=seed)


def _show(c: Certificate) -> str:
    return "; ".join(
        f"{p.probe}={p.verdict} {p.detected}/{p.live}/{p.samples} e{p.errors}" for p in c.results
    )


# ---------------------------------------------------------------- clean engine


@pytest.mark.parametrize("fixture", ["gbm", "regime", "rate", "split"])
def test_clean_engine_passes_every_probe(fixture: str) -> None:
    c = cert((), fixture, 1e6, 32)
    assert c.verdict == "PASS", _show(c)
    probes = {p.probe: p for p in c.results}
    assert probes["F-aux"].verdict == ("PASS" if fixture == "rate" else "N/A")
    assert probes["F-actions"].verdict == ("PASS" if fixture == "split" else "N/A")


def test_clean_engine_with_stops_is_not_fail() -> None:
    c = cert(STOPS, "stops", 1e6, 32)
    assert c.verdict != "FAIL", _show(c)


def test_stops_config_matches_the_engine_fixture() -> None:
    assert ExecutionConfig(**dict(STOPS)) == STOPS_CONFIG  # type: ignore[arg-type]


# ---------------------------------------------------------------- the defects


@pytest.mark.parametrize(
    ("case_id", "fields", "fixture", "cash", "stated"),
    [pytest.param(i, f, fx, cash, exp, id=i) for i, f, fx, cash, exp in CASES],
)
def test_defect_fails_exactly_through_its_probes(
    case_id: str,
    fields: tuple[tuple[str, object], ...],
    fixture: str,
    cash: float,
    stated: frozenset[str],
) -> None:
    c = cert(fields, fixture, cash, R_TABLE)
    assert c.verdict == "FAIL", _show(c)
    assert c.failing() == measured(case_id, stated), _show(c)


def test_only_the_explained_rows_deviate_and_each_keeps_its_stated_probes() -> None:
    assert set(MEASURED) == {"T1", "T2", "T3", "T4"}
    stated = {i: exp for i, _, _, _, exp in CASES}
    for case_id, (actual, reason) in MEASURED.items():
        assert actual != stated[case_id] and reason
        if case_id != "T4":
            assert stated[case_id] < actual


def _probe(c: Certificate, name: str) -> str:
    return next(p.verdict for p in c.results if p.probe == name)


def test_shifted_signal_fails_future_truncate_and_samebar() -> None:
    c = cert((("signal_shift", -1),), "gbm", 1e6, R_TABLE)
    assert c.failing() == {"F-future", "F-truncate", "F-samebar"}


def test_same_open_fill_fails_future_and_samebar_but_not_truncate() -> None:
    c = cert((("fill_timing", "same_open"),), "gbm", 1e6, R_TABLE)
    assert c.failing() == {"F-future", "F-samebar"}
    assert _probe(c, "F-truncate") == "PASS"


def test_same_close_fill_fails_samebar_only() -> None:
    c = cert((("fill_timing", "same_close"),), "gbm", 1e6, R_TABLE)
    assert c.failing() == {"F-samebar"}
    assert _probe(c, "F-future") == "PASS" and _probe(c, "F-truncate") == "PASS"


def test_bar_best_fill_fails_samebar_not_range() -> None:
    c = cert((("fill_price", "bar_best"),), "gbm", 1e6, R_TABLE)
    assert {"F-samebar", "L6-adverse"} <= c.failing()
    assert _probe(c, "L4-range") == "PASS"


@dataclasses.dataclass(frozen=True)
class Lagged:
    """Decides at bar t from bar t-1 data only: causal, though labelled same-open."""

    inner: ZMeanReversion = dataclasses.field(default_factory=ZMeanReversion)
    name: str = "lagged"

    def prepare(self, adj_close: Mapping[str, tuple[float, ...]], cfg: ExecutionConfig) -> object:
        return self.inner.prepare(adj_close, cfg)

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> Mapping[str, float]:
        return dict.fromkeys(symbols, 0.0) if t == 0 else self.inner.decide(state, t - 1, symbols)


def test_a_causal_same_open_engine_passes() -> None:
    """Truncation cannot emit a bar it does not have; that absence is not a leak."""
    backtest = make_backtest(Lagged(), ExecutionConfig(fill_timing="same_open"))
    c = certify(backtest, fixture_gbm(), r=R_TABLE, seed=0)
    assert c.verdict == "PASS", _show(c)


# ---------------------------------------------------------------- errors under corruption

CLEAN = make_backtest(ZMeanReversion())


def _has_nan(market: Market) -> bool:
    return any(math.isnan(x) for b in market.bars for f in FIELDS for x in getattr(b, f))


def raises_on_nan(market: Market) -> RunRecord:
    if _has_nan(market):
        raise ValueError("NaN in input")
    return CLEAN(market)


def test_exception_under_corruption_is_no_evidence() -> None:
    c = certify(raises_on_nan, fixture_gbm(), r=32, seed=0)
    future = {p.probe: p for p in c.results}["F-future"]
    assert future.errors > 0
    assert "ValueError" in future.detail
    assert future.live + future.errors <= future.samples
    assert c.verdict != "FAIL", _show(c)
    assert all(p.verdict != "FAIL" for p in c.results)


def test_a_backtest_that_rejects_every_perturbation_is_no_evidence() -> None:
    base = with_step_rate(fixture_split())

    def picky(market: Market) -> RunRecord:
        if market is not base:
            raise RuntimeError("perturbed input")
        return CLEAN(market)

    c = certify(picky, base, r=4, seed=0)
    assert c.verdict == "NO-EVIDENCE", _show(c)
    probes = {p.probe: p for p in c.results}
    for name in ("F-future", "F-truncate", "F-samebar", "F-aux", "F-actions"):
        assert probes[name].errors == probes[name].samples > 0
        assert probes[name].verdict == "NO-EVIDENCE"


def test_certificate_is_deterministic_per_seed() -> None:
    backtest: Backtest = CLEAN
    a = certify(backtest, fixture_gbm(), r=4, seed=3)
    b = certify(backtest, fixture_gbm(), r=4, seed=3)
    assert a == b
    assert a.seed == 3 and a.r == 4
