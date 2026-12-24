"""The catalogue: 55 rows, every expected probe is one the certifier emits."""

from __future__ import annotations

import dataclasses

import pytest

from btforensics.data import FIELDS, Bars, Market
from btforensics.data.synthetic import with_split_and_dividend
from btforensics.engine import ExecutionConfig, ZMeanReversion, adjustment_factors, make_backtest
from btforensics.engine.fixtures import SPLIT_START, fixture_gbm, fixture_rate, fixture_split
from btforensics.integrity import INVARIANTS, PROBES, certify, check_invariants
from btforensics.mutants.catalogue import CATALOGUE, CapturedFrame, vendor_adjusted

KNOWN = frozenset(PROBES) | frozenset(INVARIANTS)
CONTROLS = {"E1", "B1", "C0a", "C0b", "C1", "C2", "C3", "C4", "C5", "C6", "C7"}
CONTROLS |= {"C8", "C9", "C10", "C11"}
REVIEWER_IDS = tuple(f"R{i}" for i in range(1, 19))


def test_catalogue_ids_unique_and_probe_names_known() -> None:
    ids = [m.id for m in CATALOGUE]
    assert len(ids) == len(set(ids)) == 55
    for m in CATALOGUE:
        assert m.expected_probes <= KNOWN, (m.id, m.expected_probes - KNOWN)
        assert m.why and m.title
        if m.expected == "FAIL":
            assert m.expected_probes, m.id
        else:
            assert not m.expected_probes, m.id


def test_planted_survivor_and_control_counts() -> None:
    planted = [m.id for m in CATALOGUE if m.expected == "FAIL"]
    assert len(planted) == 36
    assert [m.id for m in CATALOGUE if m.reviewer_found] == list(REVIEWER_IDS)
    assert [m.id for m in CATALOGUE if m.cls == "blind-spot"] == ["T7", "K1", "T9", "T8"]
    assert {m.id for m in CATALOGUE if m.cls in ("equivalent", "boundary", "control")} == CONTROLS


def test_reviewer_rows_and_new_controls_are_appended_and_labelled() -> None:
    assert [m.id for m in CATALOGUE[-28:]] == [
        *("R1", "R2", "R3", "R4", "R5", "C4", "C5"),
        *("R6", "R7", "R8", "R9", "C6", "C7"),
        *(f"R{i}" for i in range(10, 19)),
        *("C8", "C9", "C10", "C11", "T9", "T8"),
    ]
    by_id = {m.id: m for m in CATALOGUE}
    want = {
        "R1": frozenset({"F-samebar", "F-sweep"}),
        "R2": frozenset({"F-samebar", "F-sweep"}),
        "R3": frozenset({"D-declared"}),
        "R4": frozenset({"L-equity"}),
        "R5": frozenset({"F-samebar", "F-sweep"}),
        "R6": frozenset({"D-declared"}),
        "R7": frozenset({"L7-income"}),
        "R8": frozenset({"L6-adverse"}),
        "R9": frozenset({"L2-fees"}),
    }
    blind_test = {"R7", "R8", "R9"}
    for mid, probes in want.items():
        m = by_id[mid]
        assert m.reviewer_found is True
        source = (
            "a blind test (24 Dec 2026)"
            if mid in blind_test
            else "an independent reviewer (18 Dec 2026)"
        )
        assert f"found by {source}" in m.why
        assert m.expected == "FAIL"
        assert m.expected_probes == probes
    for cid in ("C4", "C5", "C6", "C7"):
        m = by_id[cid]
        assert (m.cls, m.expected, m.reviewer_found) == ("control", "PASS", False)


def test_amended_expectations() -> None:
    by_id = {m.id: m for m in CATALOGUE}
    leak = frozenset({"F-future", "F-truncate", "F-samebar", "F-sweep"})
    for i in ("T1", "T2", "T3"):
        assert by_id[i].expected_probes == leak
    for i in ("T4", "X4", "X5"):
        assert by_id[i].expected_probes == {"F-samebar", "F-sweep"}
    assert by_id["T5"].expected_probes == {"F-actions", "F-truncate", "F-sweep"}


def test_captured_frame_ignores_the_frame_it_is_given() -> None:
    strategy = CapturedFrame()
    cfg = ExecutionConfig(zscore="full_sample")
    garbage = {s: (1.0,) * 300 for s in fixture_gbm().symbols}
    assert strategy.prepare(garbage, cfg) == strategy.prepare({}, cfg)


def test_captured_frame_runs_the_same_leak_as_t3() -> None:
    """Same records as T3 on the fixture it captured, so the survival is the black box's."""
    cfg = ExecutionConfig(zscore="full_sample")
    t7 = make_backtest(CapturedFrame(), cfg)(fixture_gbm())
    t3 = make_backtest(ZMeanReversion(), cfg)(fixture_gbm())
    assert t7.decisions == t3.decisions
    assert t7.fills == t3.fills
    assert t7.ledger == t3.ledger


def test_vendor_adjusted_bakes_the_back_adjustment_in() -> None:
    raw = fixture_split()
    vendor = vendor_adjusted()
    assert vendor.actions == ()
    assert vendor.aux == raw.aux
    old, new = raw.bars_of("AAA"), vendor.bars_of("AAA")
    k = adjustment_factors(old, [a for a in raw.actions if a.symbol == "AAA"], "full_sample_back")
    assert new.close == tuple(c * f for c, f in zip(old.close, k, strict=True))
    assert new.low == tuple(c * f for c, f in zip(old.low, k, strict=True))
    assert new.volume == old.volume
    assert vendor.bars_of("BBB") == raw.bars_of("BBB")


def test_vendor_adjusted_leak_is_live() -> None:
    """The reference engine decides differently on the vendor series than on raw data."""
    clean = make_backtest(ZMeanReversion())
    assert clean(vendor_adjusted()).decisions != clean(fixture_split()).decisions


def test_every_row_builds() -> None:
    for m in CATALOGUE:
        assert len(m.market()) == 300
        assert callable(m.backtest())


@pytest.mark.slow
@pytest.mark.parametrize(
    ("mid", "fixture", "probe"), [("C2", fixture_split, "F-actions"), ("C3", fixture_rate, "F-aux")]
)
def test_controls_exercise_actions_and_aux(mid: str, fixture: object, probe: str) -> None:
    """The clean engine on data with corporate actions, and with a rate, passes those probes."""
    m = {x.id: x for x in CATALOGUE}[mid]
    assert (m.cls, m.expected) == ("control", "PASS")
    assert m.market() is fixture()  # type: ignore[operator]
    c = certify(m.backtest(), m.market(), r=32, seed=0, sweep=40)
    res = {p.probe: p for p in c.results}[probe]
    assert c.verdict == "PASS"
    assert res.verdict == "PASS" and res.live > 0, res.detail


def test_x3_breaks_the_range_only_after_the_split() -> None:
    """Forward adjustment is 1 before the split and 5 after it, so every bad fill is later."""
    x3 = {m.id: m for m in CATALOGUE}["X3"]
    market = x3.market()
    split = next(a.ex_index for a in market.actions if a.kind == "split")
    res = {p.probe: p for p in check_invariants(x3.backtest()(market), market)}["L4-range"]
    assert res.verdict == "FAIL" and res.first_bar is not None and res.first_bar >= split
    assert "after it" in x3.why and "from the split on" in x3.why


def _split_from(start: float) -> Market:
    """``fixture_split`` with AAA rescaled to open its history at ``start`` instead."""
    market = fixture_gbm()
    old = market.bars_of("AAA")
    k = start / old.close[0]
    scaled = Bars(*(tuple(x * k for x in getattr(old, f)) for f in FIELDS[:4]), old.volume)
    bars = tuple(
        scaled if s == "AAA" else b for s, b in zip(market.symbols, market.bars, strict=True)
    )
    return with_split_and_dividend(
        dataclasses.replace(market, bars=bars),
        "AAA",
        split_at=150,
        ratio=5.0,
        div_at=220,
        amount=2.0,
    )


@pytest.mark.slow
def test_t5_probe_set_follows_the_price_level_not_the_defect() -> None:
    """At Rs 120 the back-adjusted AAA sits under the Rs 50 filter until the split is
    announced; at Rs 600 it clears the filter and the leak moves to future corruption."""
    t5 = {m.id: m for m in CATALOGUE}["T5"]
    assert _split_from(SPLIT_START) == fixture_split()
    low = certify(t5.backtest(), _split_from(SPLIT_START), r=32, seed=0, sweep=40)
    high = certify(t5.backtest(), _split_from(600.0), r=32, seed=0, sweep=40)
    assert low.failing() == t5.expected_probes == {"F-actions", "F-truncate", "F-sweep"}
    assert high.failing() == {"F-future"}
    assert "price level" in t5.why and "Rs 50 filter" in t5.why
