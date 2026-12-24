"""Tests for 2^k factorial attribution, Harsanyi dividends, and Shapley values."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from btforensics.attribution import (
    AttributionError,
    Factor,
    FactorialTable,
    Setup,
    ann_log_return,
    attribute,
    coalitions,
    dividends,
    run_factorial,
    shapley_by_dividends,
    shapley_by_permutation,
    sharpe_excess,
)
from btforensics.costs import FlatBps, IndiaDelivery
from btforensics.engine import ExecutionConfig, LedgerRow, Metrics, RunRecord, ZMeanReversion
from btforensics.engine.fixtures import fixture_gbm
from btforensics.engine.run import make_backtest


def _fs(*names: str) -> frozenset[str]:
    return frozenset(names)


def test_additive_game_shapley_equals_main_effects() -> None:
    """In an additive game v(S) = v0 + sum_{i in S} a_i, every interaction is 0 and phi_i = a_i."""
    v0 = 1.5
    effects = {"A": 2.0, "B": -0.5, "C": 3.25}
    factors = ("A", "B", "C")
    values: dict[frozenset[str], float | None] = {
        s: v0 + sum(effects[name] for name in s) for s in coalitions(factors)
    }
    table = FactorialTable(factors=factors, values=values)

    divs = dividends(table)
    assert math.isclose(divs[_fs()], v0, abs_tol=1e-12)
    for name, expected in effects.items():
        assert math.isclose(divs[_fs(name)], expected, abs_tol=1e-12)
    for s, d in divs.items():
        if len(s) >= 2:
            assert math.isclose(d, 0.0, abs_tol=1e-12)

    attr = attribute(table)
    assert attr.factors == factors
    assert math.isclose(attr.v_none, v0, abs_tol=1e-12)
    assert math.isclose(attr.v_all, v0 + sum(effects.values()), abs_tol=1e-12)
    for name, expected in effects.items():
        assert math.isclose(attr.phi[name], expected, abs_tol=1e-12)
        assert math.isclose(attr.main_effects[name], expected, abs_tol=1e-12)
    assert all(math.isclose(v, 0.0, abs_tol=1e-12) for v in attr.pairwise.values())
    assert math.isclose(attr.higher_order_mass, 0.0, abs_tol=1e-12)


def test_pure_interaction_split_equally() -> None:
    """Pure 2-player synergy: v = 1 only when both A and B are on -> phi_A = phi_B = 0.5."""
    table = FactorialTable(
        factors=("A", "B"),
        values={
            _fs(): 0.0,
            _fs("A"): 0.0,
            _fs("B"): 0.0,
            _fs("A", "B"): 1.0,
        },
    )

    divs = dividends(table)
    assert divs == {
        _fs(): 0.0,
        _fs("A"): 0.0,
        _fs("B"): 0.0,
        _fs("A", "B"): 1.0,
    }

    perm = shapley_by_permutation(table)
    div_phi = shapley_by_dividends(table)
    assert math.isclose(perm["A"], 0.5, abs_tol=1e-12)
    assert math.isclose(perm["B"], 0.5, abs_tol=1e-12)
    assert math.isclose(div_phi["A"], 0.5, abs_tol=1e-12)
    assert math.isclose(div_phi["B"], 0.5, abs_tol=1e-12)

    attr = attribute(table)
    assert math.isclose(attr.phi["A"], 0.5, abs_tol=1e-12)
    assert math.isclose(attr.phi["B"], 0.5, abs_tol=1e-12)
    assert attr.main_effects == {"A": 0.0, "B": 0.0}
    assert attr.pairwise == {("A", "B"): 1.0}
    assert math.isclose(attr.higher_order_mass, 0.0, abs_tol=1e-12)


def test_three_player_known_values() -> None:
    """Hand-computed 3-player game verifying Harsanyi dividends and Shapley values.

    Game definition:
        v(empty) = 0
        v(A)     = 1
        v(B)     = 2
        v(C)     = 0
        v(AB)    = 5
        v(AC)    = 1
        v(BC)    = 2
        v(ABC)   = 8

    Harsanyi dividends d(S) = sum_{T subseteq S} (-1)^(|S| - |T|) v(T):
        d(empty) = v(empty) = 0
        d(A)     = v(A) - v(empty) = 1 - 0 = 1
        d(B)     = v(B) - v(empty) = 2 - 0 = 2
        d(C)     = v(C) - v(empty) = 0 - 0 = 0
        d(AB)    = v(AB) - v(A) - v(B) + v(empty) = 5 - 1 - 2 + 0 = 2
        d(AC)    = v(AC) - v(A) - v(C) + v(empty) = 1 - 1 - 0 + 0 = 0
        d(BC)    = v(BC) - v(B) - v(C) + v(empty) = 2 - 2 - 0 + 0 = 0
        d(ABC)   = v(ABC) - v(AB) - v(AC) - v(BC) + v(A) + v(B) + v(C) - v(empty)
                 = 8 - 5 - 1 - 2 + 1 + 2 + 0 - 0 = 3

    Shapley values via equal split of dividends phi_i = sum_{S ni i} d(S) / |S|:
        phi_A = d(A)/1 + d(AB)/2 + d(AC)/2 + d(ABC)/3 = 1/1 + 2/2 + 0/2 + 3/3 = 3
        phi_B = d(B)/1 + d(AB)/2 + d(BC)/2 + d(ABC)/3 = 2/1 + 2/2 + 0/2 + 3/3 = 4
        phi_C = d(C)/1 + d(AC)/2 + d(BC)/2 + d(ABC)/3 = 0/1 + 0/2 + 0/2 + 3/3 = 1

    Shapley values via all 3! = 6 permutations (marginal contributions (A, B, C)):
        (A, B, C): A = 1 - 0 = 1, B = 5 - 1 = 4, C = 8 - 5 = 3
        (A, C, B): A = 1 - 0 = 1, C = 1 - 1 = 0, B = 8 - 1 = 7
        (B, A, C): B = 2 - 0 = 2, A = 5 - 2 = 3, C = 8 - 5 = 3
        (B, C, A): B = 2 - 0 = 2, C = 2 - 2 = 0, A = 8 - 2 = 6
        (C, A, B): C = 0 - 0 = 0, A = 1 - 0 = 1, B = 8 - 1 = 7
        (C, B, A): C = 0 - 0 = 0, B = 2 - 0 = 2, A = 8 - 2 = 6
        Averages:
            phi_A = (1 + 1 + 3 + 6 + 1 + 6) / 6 = 18 / 6 = 3
            phi_B = (4 + 7 + 2 + 2 + 7 + 2) / 6 = 24 / 6 = 4
            phi_C = (3 + 0 + 3 + 0 + 0 + 0) / 6 =  6 / 6 = 1

    Efficiency check (identity): phi_A + phi_B + phi_C = 3 + 4 + 1 = 8 = v(ABC) - v(empty).
    Higher-order mass (|S| >= 3): |d(ABC)| = 3.
    """
    table = FactorialTable(
        factors=("A", "B", "C"),
        values={
            _fs(): 0.0,
            _fs("A"): 1.0,
            _fs("B"): 2.0,
            _fs("C"): 0.0,
            _fs("A", "B"): 5.0,
            _fs("A", "C"): 1.0,
            _fs("B", "C"): 2.0,
            _fs("A", "B", "C"): 8.0,
        },
    )

    expected_divs = {
        _fs(): 0.0,
        _fs("A"): 1.0,
        _fs("B"): 2.0,
        _fs("C"): 0.0,
        _fs("A", "B"): 2.0,
        _fs("A", "C"): 0.0,
        _fs("B", "C"): 0.0,
        _fs("A", "B", "C"): 3.0,
    }
    divs = dividends(table)
    assert list(divs.keys()) == list(coalitions(("A", "B", "C")))
    for s, expected in expected_divs.items():
        assert math.isclose(divs[s], expected, abs_tol=1e-12)

    perm = shapley_by_permutation(table)
    div_phi = shapley_by_dividends(table)
    for name, expected in (("A", 3.0), ("B", 4.0), ("C", 1.0)):
        assert math.isclose(perm[name], expected, abs_tol=1e-12)
        assert math.isclose(div_phi[name], expected, abs_tol=1e-12)

    attr = attribute(table)
    assert math.isclose(attr.v_none, 0.0, abs_tol=1e-12)
    assert math.isclose(attr.v_all, 8.0, abs_tol=1e-12)
    assert attr.main_effects == {"A": 1.0, "B": 2.0, "C": 0.0}
    assert attr.pairwise == {("A", "B"): 2.0, ("A", "C"): 0.0, ("B", "C"): 0.0}
    assert math.isclose(attr.higher_order_mass, 3.0, abs_tol=1e-12)
    assert math.isclose(sum(attr.phi.values()), attr.v_all - attr.v_none, abs_tol=1e-12)


@st.composite
def _random_integer_game(draw: st.DrawFn) -> FactorialTable:
    k = draw(st.integers(min_value=1, max_value=5))
    factors = tuple(f"F{i}" for i in range(k))
    coals = coalitions(factors)
    vals = draw(
        st.lists(
            st.integers(min_value=-10, max_value=10),
            min_size=len(coals),
            max_size=len(coals),
        )
    )
    values: dict[frozenset[str], float | None] = {
        c: float(v) for c, v in zip(coals, vals, strict=True)
    }
    return FactorialTable(factors=factors, values=values)


@given(table=_random_integer_game())
def test_permutation_and_dividend_shapley_agree_on_random_games(
    table: FactorialTable,
) -> None:
    """Permutation and Harsanyi-dividend Shapley values agree on random k in 1..5 games."""
    perm = shapley_by_permutation(table)
    div_phi = shapley_by_dividends(table)
    attr = attribute(table)

    for name in table.factors:
        assert math.isclose(perm[name], div_phi[name], abs_tol=1e-9, rel_tol=0.0)
        assert math.isclose(attr.phi[name], perm[name], abs_tol=1e-9, rel_tol=0.0)

    assert math.isclose(
        math.fsum(attr.phi.values()),
        attr.v_all - attr.v_none,
        abs_tol=1e-9,
        rel_tol=0.0,
    )
    assert math.isclose(
        math.fsum(attr.dividends.values()),
        attr.v_all,
        abs_tol=1e-9,
        rel_tol=0.0,
    )


def test_run_factorial_on_gbm_two_factors() -> None:
    """Real 2^2 factorial on fixture_gbm produces 4 finite cells and valid attribution."""
    market = fixture_gbm()
    base = Setup(
        strategy=ZMeanReversion(),
        cfg=ExecutionConfig(),
        costs=IndiaDelivery(),
    )
    factors = (
        Factor("zero_costs", lambda s: replace(s, costs=FlatBps(0.0))),
        Factor("no_slippage", lambda s: replace(s, cfg=replace(s.cfg, slippage_bps=0.0))),
    )

    table_ret = run_factorial(market, base, factors, ann_log_return)
    expected_order = (
        _fs(),
        _fs("zero_costs"),
        _fs("no_slippage"),
        _fs("zero_costs", "no_slippage"),
    )
    assert table_ret.factors == ("zero_costs", "no_slippage")
    assert tuple(table_ret.values.keys()) == expected_order
    assert len(table_ret.values) == 4
    assert all(v is not None and math.isfinite(v) for v in table_ret.values.values())

    attr_ret = attribute(table_ret)
    assert math.isclose(
        math.fsum(attr_ret.phi.values()),
        attr_ret.v_all - attr_ret.v_none,
        abs_tol=1e-9,
    )
    assert math.isclose(attr_ret.higher_order_mass, 0.0, abs_tol=1e-12)

    table_sr = run_factorial(
        market,
        base,
        factors,
        lambda rec: sharpe_excess(rec, market),
    )
    assert len(table_sr.values) == 4
    attr_sr = attribute(table_sr)
    assert math.isclose(
        math.fsum(attr_sr.phi.values()),
        attr_sr.v_all - attr_sr.v_none,
        abs_tol=1e-9,
    )


def test_invalid_cell_raises() -> None:
    """None, NaN, inf, or missing cells raise AttributionError naming the coalition."""
    table_none = FactorialTable(
        factors=("A", "B"),
        values={
            _fs(): 0.0,
            _fs("A"): 1.0,
            _fs("B"): 2.0,
            _fs("A", "B"): None,
        },
    )
    for fn in (dividends, shapley_by_permutation, shapley_by_dividends, attribute):
        with pytest.raises(AttributionError, match=r"\{A, B\}"):
            fn(table_none)

    table_nan = FactorialTable(
        factors=("A", "B"),
        values={
            _fs(): 0.0,
            _fs("A"): math.nan,
            _fs("B"): 2.0,
            _fs("A", "B"): 3.0,
        },
    )
    with pytest.raises(AttributionError, match=r"\{A\}"):
        attribute(table_nan)

    table_inf = FactorialTable(
        factors=("A",),
        values={_fs(): 0.0, _fs("A"): math.inf},
    )
    with pytest.raises(AttributionError, match=r"\{A\}"):
        attribute(table_inf)

    table_missing = FactorialTable(
        factors=("A", "B"),
        values={_fs(): 0.0, _fs("A"): 1.0, _fs("A", "B"): 3.0},
    )
    with pytest.raises(AttributionError, match=r"\{B\}"):
        attribute(table_missing)

    table_empty_bad = FactorialTable(
        factors=("A",),
        values={_fs(): None, _fs("A"): 1.0},
    )
    with pytest.raises(AttributionError, match=r"\{\}"):
        attribute(table_empty_bad)

    # End-to-end: run_factorial stores None on non-finite response, attribute raises.
    market = fixture_gbm()
    base = Setup(strategy=ZMeanReversion(), cfg=ExecutionConfig(), costs=FlatBps(0.0))
    factors = (Factor("m1_bad_ann", lambda s: replace(s, cfg=replace(s.cfg, ann_factor=365.0))),)

    def _bad_response(rec: RunRecord) -> float:
        return math.nan if rec.metrics.ann_factor == 365.0 else ann_log_return(rec)

    table_from_run = run_factorial(market, base, factors, _bad_response)
    assert table_from_run.values[_fs()] is not None
    assert table_from_run.values[_fs("m1_bad_ann")] is None
    with pytest.raises(AttributionError, match=r"\{m1_bad_ann\}"):
        attribute(table_from_run)


def test_response_helpers_and_edge_cases() -> None:
    """Verify sharpe_excess ignores reported metrics and handles empty/non-positive ledgers."""
    market = fixture_gbm()
    rec_ref = make_backtest(ZMeanReversion(), ExecutionConfig(), FlatBps(0.0))(market)
    rec_m1 = make_backtest(
        ZMeanReversion(),
        ExecutionConfig(ann_factor=365.0),
        FlatBps(0.0),
    )(market)

    # Engine-reported Sharpe differs under M1, but sharpe_excess recomputes identically.
    assert not math.isclose(rec_ref.metrics.sharpe, rec_m1.metrics.sharpe, abs_tol=1e-9)
    assert math.isclose(
        sharpe_excess(rec_ref, market),
        sharpe_excess(rec_m1, market),
        abs_tol=1e-12,
    )

    # Empty ledger returns NaN for both response helpers.
    empty_rec = RunRecord(
        decisions=(),
        fills=(),
        ledger=(),
        metrics=Metrics(0.0, 0.0, 0.0, 0.0, 252.0),
        initial_cash=1_000_000.0,
        leverage_allowed=False,
        slippage_bps=0.0,
        dividends=(),
        interest=(),
    )
    assert math.isnan(ann_log_return(empty_rec))
    assert math.isnan(sharpe_excess(empty_rec, market))

    # Non-positive final equity yields NaN from ann_log_return.
    zero_eq_rec = replace(empty_rec, ledger=(LedgerRow(0, 0.0, (), 0.0),))
    assert math.isnan(ann_log_return(zero_eq_rec))


def test_table_and_runner_validation_errors() -> None:
    """Verify factor count cap (k <= 6), uniqueness, unexpected keys, and k = 0."""
    too_many = tuple(f"F{i}" for i in range(7))
    with pytest.raises(AttributionError, match="at most 6"):
        FactorialTable(factors=too_many, values={})

    with pytest.raises(AttributionError, match="duplicate"):
        FactorialTable(factors=("A", "A"), values={})

    extra_table = FactorialTable(
        factors=("A",),
        values={_fs(): 0.0, _fs("A"): 1.0, _fs("B"): 2.0},
    )
    with pytest.raises(AttributionError, match="unexpected"):
        attribute(extra_table)

    # k = 0 empty factor set works cleanly.
    zero_table = FactorialTable(factors=(), values={_fs(): 4.0})
    zero_attr = attribute(zero_table)
    assert zero_attr.phi == {}
    assert zero_attr.main_effects == {}
    assert zero_attr.pairwise == {}
    assert zero_attr.higher_order_mass == 0.0
    assert zero_attr.v_none == 4.0
    assert zero_attr.v_all == 4.0

    # Setup and Factor validation.
    with pytest.raises(ValueError, match="initial_cash"):
        Setup(ZMeanReversion(), ExecutionConfig(), FlatBps(0.0), initial_cash=0.0)
    with pytest.raises(ValueError, match="non-empty"):
        Factor("", lambda s: s)

    # run_factorial guards k > 6 and duplicate names before executing backtests.
    market = fixture_gbm()
    base = Setup(ZMeanReversion(), ExecutionConfig(), FlatBps(0.0))
    seven = [Factor(f"F{i}", lambda s: s) for i in range(7)]
    with pytest.raises(AttributionError, match="at most 6"):
        run_factorial(market, base, seven, ann_log_return)
    dups = [Factor("A", lambda s: s), Factor("A", lambda s: s)]
    with pytest.raises(AttributionError, match="duplicate"):
        run_factorial(market, base, dups, ann_log_return)


def test_a_response_in_rupees_is_not_failed_for_rounding() -> None:
    """Values near 1e9 carry float cancellation near 1e-7, above the absolute tolerance."""
    factors = ("A", "B", "C", "D", "E", "F")
    values: dict[frozenset[str], float | None] = {
        s: 1e9 * math.sin(1.0 + sum(3.7 ** (factors.index(n) + 1) for n in s))
        for s in coalitions(factors)
    }
    attr = attribute(FactorialTable(factors=factors, values=values))
    assert math.isclose(math.fsum(attr.phi.values()), attr.v_all - attr.v_none, rel_tol=1e-9)
