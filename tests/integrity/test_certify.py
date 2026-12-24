"""The certificate: every catalogue defect fails through the probes that should see it."""

from __future__ import annotations

import dataclasses
import math
import random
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
from btforensics.integrity import Certificate, NotRepeatable, certify
from btforensics.integrity.probes import canonical, corrupt_suffix, prefix_diff

pytestmark = pytest.mark.slow  # full certifier runs; CI runs them, `-m "not slow"` skips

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
    (
        "T1",
        (("signal_shift", -1),),
        "gbm",
        1e6,
        frozenset({"F-sweep", "F-future", "F-truncate", "F-samebar"}),
    ),
    (
        "T2",
        (("window", "centred"),),
        "gbm",
        1e6,
        frozenset({"F-sweep", "F-future", "F-truncate", "F-samebar"}),
    ),
    (
        "T3",
        (("zscore", "full_sample"),),
        "gbm",
        1e6,
        frozenset({"F-sweep", "F-future", "F-truncate", "F-samebar"}),
    ),
    ("T4", (("fill_timing", "same_open"),), "gbm", 1e6, frozenset({"F-sweep", "F-samebar"})),
    ("X4", (("fill_timing", "same_close"),), "gbm", 1e6, frozenset({"F-sweep", "F-samebar"})),
    (
        "X2",
        (("fill_price", "bar_best"),),
        "gbm",
        1e6,
        frozenset({"F-sweep", "F-samebar", "L6-adverse"}),
    ),
    (
        "T5",
        (("adjustment", "full_sample_back"),),
        "split",
        1e6,
        frozenset({"F-sweep", "F-actions", "F-truncate"}),
    ),
    (
        "T6",
        (("rf_from", "auction_date"),),
        "rate",
        1e6,
        frozenset({"F-aux", "L7-income", "M-recompute"}),
    ),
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
    ("X5", (("cap_volume", "same_bar"),), "gbm", 5e9, frozenset({"F-sweep", "F-samebar"})),
    ("M1", (("ann_factor", 365.0),), "gbm", 1e6, frozenset({"M-recompute"})),
    ("M2", (("sharpe_on_excess", False),), "rate", 1e6, frozenset({"M-recompute"})),
)


@cache
def cert(
    fields: tuple[tuple[str, object], ...], fixture: str, cash: float, r: int, seed: int = 0
) -> Certificate:
    cfg = ExecutionConfig(**dict(fields))  # type: ignore[arg-type]
    backtest = make_backtest(ZMeanReversion(), cfg, initial_cash=cash)
    # 40 of 300 bars keep this table fast; the catalogue runs every bar.
    return certify(backtest, FIXTURES[fixture](), r=r, seed=seed, sweep=40)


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
    ("fields", "fixture", "cash", "expected"),
    [pytest.param(f, fx, cash, exp, id=i) for i, f, fx, cash, exp in CASES],
)
def test_defect_fails_exactly_through_its_probes(
    fields: tuple[tuple[str, object], ...], fixture: str, cash: float, expected: frozenset[str]
) -> None:
    c = cert(fields, fixture, cash, R_TABLE)
    assert c.verdict == "FAIL", _show(c)
    assert c.failing() == expected, _show(c)


def _probe(c: Certificate, name: str) -> str:
    return next(p.verdict for p in c.results if p.probe == name)


def test_shifted_signal_fails_future_truncate_and_samebar() -> None:
    c = cert((("signal_shift", -1),), "gbm", 1e6, R_TABLE)
    assert c.failing() == {"F-sweep", "F-future", "F-truncate", "F-samebar"}


def test_same_open_fill_fails_samebar_only() -> None:
    c = cert((("fill_timing", "same_open"),), "gbm", 1e6, R_TABLE)
    assert c.failing() == {"F-sweep", "F-samebar"}
    assert _probe(c, "F-future") == "PASS" and _probe(c, "F-truncate") == "PASS"


def _suffix_hits(fields: tuple[tuple[str, object], ...], *, by_exec_time: bool) -> int:
    """Suffix-corruption detections over fixed cuts, comparing by bar or by exec time."""
    backtest = make_backtest(ZMeanReversion(), ExecutionConfig(**dict(fields)))  # type: ignore[arg-type]
    market = fixture_gbm()
    base = canonical(backtest(market))
    hits = 0
    for c in range(30, 290, 13):
        pert = canonical(backtest(corrupt_suffix(market, c, "x100", random.Random(c))))
        hits += prefix_diff(base, pert, c, by_exec_time=by_exec_time) is not None
    return hits


def test_time_indexed_comparison_would_catch_same_open() -> None:
    """Why F-future is bar-indexed: it mirrors the conventional check, which misses this.

    A same-open decision at c+1 executes at the open of c+1 but reads close[c+1]. Compared
    by exec_time, suffix corruption sees it; compared by bar <= c, as shipped detectors
    do, it cannot. The fill-time probe F-samebar is what catches it in the certificate.
    """
    same_open = (("fill_timing", "same_open"),)
    assert _suffix_hits(same_open, by_exec_time=True) > 0
    assert _suffix_hits(same_open, by_exec_time=False) == 0
    assert _suffix_hits((), by_exec_time=True) == _suffix_hits((), by_exec_time=False) == 0


def test_same_close_fill_fails_samebar_only() -> None:
    c = cert((("fill_timing", "same_close"),), "gbm", 1e6, R_TABLE)
    assert c.failing() == {"F-sweep", "F-samebar"}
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
    c = certify(backtest, fixture_gbm(), r=R_TABLE, seed=0, sweep=40)
    assert c.verdict == "PASS", _show(c)


# ---------------------------------------------------------------- self-declared metadata


def _relabel(backtest: Backtest, inputs: tuple[str, ...] | None, next_bar: bool) -> Backtest:
    """Rewrite only each fill's declared inputs or its exec_time stamp, nothing it did."""

    def wrapped(market: Market) -> RunRecord:
        rec = backtest(market)
        fills = tuple(
            dataclasses.replace(
                f,
                inputs=f.inputs if inputs is None else inputs,
                exec_time=(f.bar + 1, 555) if next_bar else f.exec_time,
            )
            for f in rec.fills
        )
        return dataclasses.replace(rec, fills=fills)

    return wrapped


@pytest.mark.parametrize(
    ("config", "cash", "inputs", "next_bar"),
    [
        pytest.param(("cap_volume", "same_bar"), 5e9, ("open", "volume"), False, id="X5-inputs"),
        pytest.param(("cap_volume", "same_bar"), 5e9, None, True, id="X5-next-bar"),
        pytest.param(("fill_price", "bar_best"), 1e6, ("open", "high", "low"), False, id="X2"),
    ],
)
def test_relabelled_fills_still_fail_the_fill_time_rule(
    config: tuple[str, object], cash: float, inputs: tuple[str, ...] | None, next_bar: bool
) -> None:
    """The certifier's own rule table, not the record, says what a fill may read and when."""
    cfg = ExecutionConfig(**dict([config]))  # type: ignore[arg-type]
    backtest = _relabel(make_backtest(ZMeanReversion(), cfg, initial_cash=cash), inputs, next_bar)
    c = certify(backtest, fixture_gbm(), r=R_TABLE, seed=0, sweep=40)
    assert c.verdict == "FAIL", _show(c)
    assert {"D-declared", "F-samebar"} <= c.failing(), _show(c)


# ---------------------------------------------------------------- errors under corruption

CLEAN = make_backtest(ZMeanReversion())


def _has_nan(market: Market) -> bool:
    return any(math.isnan(x) for b in market.bars for f in FIELDS for x in getattr(b, f))


def raises_on_nan(market: Market) -> RunRecord:
    if _has_nan(market):
        raise ValueError("NaN in input")
    return CLEAN(market)


def test_exception_under_corruption_is_no_evidence() -> None:
    c = certify(raises_on_nan, fixture_gbm(), r=32, seed=0, sweep=40)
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

    c = certify(picky, base, r=4, seed=0, sweep=40)
    assert c.verdict == "NO-EVIDENCE", _show(c)
    probes = {p.probe: p for p in c.results}
    for name in ("F-future", "F-truncate", "F-samebar", "F-aux", "F-actions"):
        assert probes[name].errors == probes[name].samples > 0
        assert probes[name].verdict == "NO-EVIDENCE"


def test_certificate_is_deterministic_per_seed() -> None:
    backtest: Backtest = CLEAN
    a = certify(backtest, fixture_gbm(), r=4, seed=3, sweep=40)
    b = certify(backtest, fixture_gbm(), r=4, seed=3, sweep=40)
    assert a == b
    assert a.seed == 3 and a.r == 4


def test_reviewer_defects_and_metric_convention_controls() -> None:
    r1 = cert((("fill_timing", "next_close"), ("cap_volume", "same_bar")), "gbm", 5e9, 32)
    assert r1.verdict == "FAIL" and r1.failing() == {"F-sweep", "F-samebar"}, _show(r1)
    r2 = cert((*STOPS, ("stop_trigger", "close_confirmed")), "stops", 1e6, 32)
    assert r2.verdict == "FAIL" and r2.failing() == {"F-sweep", "F-samebar"}, _show(r2)
    r4 = cert((("mark_at", "high"),), "gbm", 1e6, R_TABLE)
    assert r4.verdict == "FAIL" and r4.failing() == {"L-equity"}, _show(r4)
    c4 = cert((("sharpe_ddof", 1),), "gbm", 1e6, R_TABLE)
    assert c4.verdict == "PASS", _show(c4)
    c5 = cert((("dd_peak", "initial_cash"),), "gbm", 1e6, R_TABLE)
    assert c5.verdict == "PASS", _show(c5)


def test_a_backtest_that_changes_between_runs_is_refused_not_failed() -> None:
    inner = make_backtest(ZMeanReversion())
    runs = 0

    def drifting(market: Market) -> RunRecord:
        nonlocal runs
        runs += 1
        rec = inner(market)
        return dataclasses.replace(
            rec, metrics=dataclasses.replace(rec.metrics, sharpe=float(runs))
        )

    with pytest.raises(NotRepeatable, match="random seed"):
        certify(drifting, fixture_gbm(), r=1)
