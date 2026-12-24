"""Tests for MACrossover, Momentum12_1, and RSIReversion."""

from __future__ import annotations

import math

import pytest

from btforensics.engine import ExecutionConfig, Strategy, make_backtest
from btforensics.engine.fixtures import fixture_gbm
from btforensics.engine.strategies import MACrossover, Momentum12_1, RSIReversion
from btforensics.integrity import certify, check_invariants


def _monotonic_3sym(n: int = 300) -> dict[str, tuple[float, ...]]:
    return {
        "AAA": tuple(100.0 * (1.0005**t) for t in range(n)),
        "BBB": tuple(100.0 * (1.0020**t) for t in range(n)),
        "CCC": tuple(100.0 * (0.9990**t) for t in range(n)),
    }


# ---------------------------------------------------------------- names & validation


def test_strategy_names() -> None:
    assert MACrossover(10, 100).name == "ma(10,100)"
    assert Momentum12_1(3).name == "mom12-1(top3)"
    assert RSIReversion(30.0, 60.0).name == "rsi14(30,60)"
    assert RSIReversion(25.5, 65.5, period=7).name == "rsi7(25.5,65.5)"


@pytest.mark.parametrize(
    ("fast", "slow"),
    [(4, 4), (5, 4), (0, 4), (-1, 4)],
)
def test_ma_invalid_parameters_raise(fast: int, slow: int) -> None:
    with pytest.raises(ValueError):
        MACrossover(fast, slow)


@pytest.mark.parametrize(
    ("top_k", "rebalance_every"),
    [(0, 21), (-2, 21), (1, 0), (1, -5)],
)
def test_momentum_invalid_parameters_raise(top_k: int, rebalance_every: int) -> None:
    with pytest.raises(ValueError):
        Momentum12_1(top_k, rebalance_every)


@pytest.mark.parametrize(
    ("entry", "exit_", "period"),
    [
        (50.0, 50.0, 14),
        (60.0, 30.0, 14),
        (30.0, 60.0, 1),
        (30.0, 60.0, 0),
        (math.nan, 60.0, 14),
        (30.0, math.inf, 14),
    ],
)
def test_rsi_invalid_parameters_raise(entry: float, exit_: float, period: int) -> None:
    with pytest.raises(ValueError):
        RSIReversion(entry, exit_, period)


# ---------------------------------------------------------------- MACrossover


def test_ma_hand_series_signal_at_each_bar() -> None:
    # Hand series of 8 prices with fast=2, slow=4:
    # prices = [10, 10, 12, 16, 6, 6, 8, 20]
    # t=0: <4 obs -> fast=NaN, slow=NaN -> False
    # t=1: <4 obs -> fast=(10+10)/2=10, slow=NaN -> False
    # t=2: <4 obs -> fast=(10+12)/2=11, slow=NaN -> False
    # t=3: fast=(12+16)/2=14, slow=(10+10+12+16)/4=12 -> 14 > 12 -> True
    # t=4: fast=(16+6)/2=11,  slow=(10+12+16+6)/4=11  -> 11 > 11 -> False (tie)
    # t=5: fast=(6+6)/2=6,    slow=(12+16+6+6)/4=10   -> 6 > 10  -> False
    # t=6: fast=(6+8)/2=7,    slow=(16+6+6+8)/4=9     -> 7 > 9   -> False
    # t=7: fast=(8+20)/2=14,  slow=(6+6+8+20)/4=10    -> 14 > 10 -> True
    prices = (10.0, 10.0, 12.0, 16.0, 6.0, 6.0, 8.0, 20.0)
    expected = (False, False, False, True, False, False, False, True)
    strat = MACrossover(fast=2, slow=4)
    state = strat.prepare({"AAA": prices}, ExecutionConfig())

    assert state.signal["AAA"] == expected
    assert all(math.isnan(x) for x in state.slow["AAA"][:3])
    assert state.fast["AAA"][3:] == (14.0, 11.0, 6.0, 7.0, 14.0)
    assert state.slow["AAA"][3:] == (12.0, 11.0, 10.0, 9.0, 10.0)
    for t, active in enumerate(expected):
        assert strat.decide(state, t, ("AAA",)) == {"AAA": 1.0 if active else 0.0}


def test_ma_equal_weight_across_active_symbols() -> None:
    adj = {
        "AAA": (10.0, 10.0, 12.0, 16.0),  # t=3: fast=14 > slow=12 -> active
        "BBB": (16.0, 14.0, 12.0, 10.0),  # t=3: fast=11 < slow=13 -> inactive
        "CCC": (10.0, 10.0, 10.0, 14.0),  # t=3: fast=12 > slow=11 -> active
    }
    strat = MACrossover(fast=2, slow=4)
    state = strat.prepare(adj, ExecutionConfig())
    syms = ("AAA", "BBB", "CCC")
    assert strat.decide(state, 2, syms) == {"AAA": 0.0, "BBB": 0.0, "CCC": 0.0}
    assert strat.decide(state, 3, syms) == {"AAA": 0.5, "BBB": 0.0, "CCC": 0.5}


def test_ma_signal_shift_and_centred_window() -> None:
    prices = (10.0, 10.0, 12.0, 16.0, 6.0, 6.0, 8.0, 20.0)
    strat = MACrossover(fast=2, slow=4)

    shifted_fwd = strat.prepare({"AAA": prices}, ExecutionConfig(signal_shift=-1))
    assert shifted_fwd.signal["AAA"] == (False, False, True, False, False, False, True, False)

    shifted_lag = strat.prepare({"AAA": prices}, ExecutionConfig(signal_shift=1))
    assert shifted_lag.signal["AAA"] == (False, False, False, False, True, False, False, False)

    # Centred windows: fast=2 -> left=right=1 (width 3); slow=4 -> left=right=2 (width 5).
    # t=2: fast=(10+12+16)/3=38/3 > slow=(10+10+12+16+6)/5=54/5 -> True
    # t=3: fast=(12+16+6)/3=34/3  > slow=(10+12+16+6+6)/5=50/5  -> True
    # t=4: fast=(16+6+6)/3=28/3   < slow=(12+16+6+6+8)/5=48/5   -> False
    # t=5: fast=(6+6+8)/3=20/3    < slow=(16+6+6+8+20)/5=56/5   -> False
    # t=0,1,6,7: slow window out of bounds -> NaN -> False
    centred = strat.prepare({"AAA": prices}, ExecutionConfig(window="centred"))
    assert centred.signal["AAA"] == (False, False, True, True, False, False, False, False)


# ---------------------------------------------------------------- RSIReversion


def test_rsi_hand_series_wilder_averages_and_rsi() -> None:
    """Verify Wilder-smoothed averages and RSI by hand on 6 prices with period=3.

    prices = [10, 13, 10, 16, 19, 13]
    deltas:
      t=1: +3 (gain=3, loss=0)
      t=2: -3 (gain=0, loss=3)
      t=3: +6 (gain=6, loss=0)
      t=4: +3 (gain=3, loss=0)
      t=5: -6 (gain=0, loss=6)
    t=0,1,2: undefined (NaN).
    t=3 (seed = simple average of first 3 gains/losses):
      avg_gain = (3 + 0 + 6) / 3 = 3.0
      avg_loss = (0 + 3 + 0) / 3 = 1.0
      RSI = 100 - 100 / (1 + 3 / 1) = 75.0
    t=4 (Wilder update with gain=3, loss=0):
      avg_gain = (3 * 2 + 3) / 3 = 3.0
      avg_loss = (1 * 2 + 0) / 3 = 2/3
      RSI = 100 - 100 / (1 + 3 / (2/3)) = 100 - 100 / 5.5 = 900/11
    t=5 (Wilder update with gain=0, loss=6):
      avg_gain = (3 * 2 + 0) / 3 = 2.0
      avg_loss = ((2/3) * 2 + 6) / 3 = 22/9
      RSI = 100 - 100 / (1 + 2 / (22/9)) = 100 - 100 / (20/11) = 45.0
    """
    prices = (10.0, 13.0, 10.0, 16.0, 19.0, 13.0)
    strat = RSIReversion(entry=30.0, exit=60.0, period=3)
    state = strat.prepare({"AAA": prices}, ExecutionConfig())

    ag = state.avg_gain["AAA"]
    al = state.avg_loss["AAA"]
    rsi = state.rsi["AAA"]

    for t in range(3):
        assert math.isnan(ag[t])
        assert math.isnan(al[t])
        assert math.isnan(rsi[t])

    expected_ag = {3: 3.0, 4: 3.0, 5: 2.0}
    expected_al = {3: 1.0, 4: 2.0 / 3.0, 5: 22.0 / 9.0}
    expected_rsi = {3: 75.0, 4: 900.0 / 11.0, 5: 45.0}
    for t in (3, 4, 5):
        assert math.isclose(ag[t], expected_ag[t], rel_tol=1e-12)
        assert math.isclose(al[t], expected_al[t], rel_tol=1e-12)
        assert math.isclose(rsi[t], expected_rsi[t], rel_tol=1e-12)


def test_rsi_zero_loss_is_100() -> None:
    prices = (10.0, 11.0, 12.0, 13.0, 14.0)
    strat = RSIReversion(entry=30.0, exit=60.0, period=3)
    state = strat.prepare({"AAA": prices}, ExecutionConfig())
    assert state.rsi["AAA"][3] == 100.0
    assert state.rsi["AAA"][4] == 100.0


def test_rsi_state_machine_hysteresis_weights_and_shift() -> None:
    # period=3, entry=35, exit=65:
    # t=3: RSI=0.0 (<35) -> enter (True)
    # t=4: RSI=33.33 -> stay True
    # t=5: RSI=55.56 (between 35 and 65) -> stay True
    # t=6: RSI=77.78 (>65) -> exit (False)
    # t=7: RSI=51.85 (between 35 and 65) -> stay False
    prices = (100.0, 97.0, 94.0, 91.0, 94.0, 97.0, 103.0, 99.0)
    strat = RSIReversion(entry=35.0, exit=65.0, period=3)
    state = strat.prepare({"AAA": prices}, ExecutionConfig())
    assert state.held["AAA"] == (False, False, False, True, True, True, False, False)

    shifted = strat.prepare({"AAA": prices}, ExecutionConfig(signal_shift=-1))
    assert shifted.held["AAA"] == (False, False, True, True, True, False, False, False)
    assert math.isnan(shifted.rsi["AAA"][-1])

    multi = strat.prepare(
        {
            "AAA": (100.0, 97.0, 94.0, 91.0),
            "BBB": (100.0, 103.0, 106.0, 109.0),
            "CCC": (100.0, 98.0, 96.0, 94.0),
        },
        ExecutionConfig(),
    )
    syms = ("AAA", "BBB", "CCC")
    assert strat.decide(multi, 2, syms) == {"AAA": 0.0, "BBB": 0.0, "CCC": 0.0}
    assert strat.decide(multi, 3, syms) == {"AAA": 0.5, "BBB": 0.0, "CCC": 0.5}


# ---------------------------------------------------------------- Momentum12_1


def test_momentum_monotonic_trends_rebalance_schedule() -> None:
    adj = _monotonic_3sym(300)
    syms = ("AAA", "BBB", "CCC")
    strat = Momentum12_1(top_k=1, rebalance_every=21)
    state = strat.prepare(adj, ExecutionConfig())

    for t in range(252):
        assert strat.decide(state, t, syms) == {"AAA": 0.0, "BBB": 0.0, "CCC": 0.0}
    for t in range(252, 300):
        assert strat.decide(state, t, syms) == {"AAA": 0.0, "BBB": 1.0, "CCC": 0.0}


def test_momentum_holds_constant_between_rebalances_and_switches_on_rebalance() -> None:
    # rebalance_every=20 -> first rebalance bar >= 252 is t=260, next is t=280.
    # BBB surges after t=240 so its raw score overtakes AAA by t=275, yet holdings must
    # remain AAA throughout 260..279 and switch to BBB only at t=280.
    n = 300
    adj = {
        "AAA": tuple(100.0 * (1.002**t) for t in range(n)),
        "BBB": tuple(100.0 if t <= 240 else 100.0 * (1.05 ** (t - 240)) for t in range(n)),
        "CCC": tuple(100.0 * (0.999**t) for t in range(n)),
    }
    syms = ("AAA", "BBB", "CCC")
    strat = Momentum12_1(top_k=1, rebalance_every=20)
    state = strat.prepare(adj, ExecutionConfig())

    assert state.scores["BBB"][275] > state.scores["AAA"][275]
    for t in range(260):
        assert strat.decide(state, t, syms) == {"AAA": 0.0, "BBB": 0.0, "CCC": 0.0}
    for t in range(260, 280):
        assert strat.decide(state, t, syms) == {"AAA": 1.0, "BBB": 0.0, "CCC": 0.0}
    for t in range(280, n):
        assert strat.decide(state, t, syms) == {"AAA": 0.0, "BBB": 1.0, "CCC": 0.0}


def test_momentum_tie_break_and_signal_shift() -> None:
    n = 300
    up = tuple(100.0 * (1.001**t) for t in range(n))
    down = tuple(100.0 * (0.999**t) for t in range(n))
    adj = {"BBB": up, "CCC": down, "AAA": up}
    syms = ("BBB", "CCC", "AAA")

    strat1 = Momentum12_1(top_k=1, rebalance_every=21)
    st1 = strat1.prepare(adj, ExecutionConfig())
    assert strat1.decide(st1, 252, syms) == {"BBB": 0.0, "CCC": 0.0, "AAA": 1.0}

    strat2 = Momentum12_1(top_k=2, rebalance_every=21)
    st2 = strat2.prepare(adj, ExecutionConfig())
    assert strat2.decide(st2, 252, syms) == {"BBB": 0.5, "CCC": 0.0, "AAA": 0.5}

    st_fwd = strat1.prepare(adj, ExecutionConfig(signal_shift=-1))
    assert strat1.decide(st_fwd, 251, syms) == {"BBB": 0.0, "CCC": 0.0, "AAA": 1.0}
    assert strat1.decide(st_fwd, n - 1, syms) == {"BBB": 0.0, "CCC": 0.0, "AAA": 0.0}

    st_lag = strat1.prepare(adj, ExecutionConfig(signal_shift=1))
    assert strat1.decide(st_lag, 0, syms) == {"BBB": 0.0, "CCC": 0.0, "AAA": 0.0}
    assert strat1.decide(st_lag, 252, syms) == {"BBB": 0.0, "CCC": 0.0, "AAA": 0.0}
    assert strat1.decide(st_lag, 253, syms) == {"BBB": 0.0, "CCC": 0.0, "AAA": 1.0}


# ---------------------------------------------------------------- engine & certification


CASE_STRATEGIES: tuple[Strategy, ...] = (
    MACrossover(fast=10, slow=50),
    Momentum12_1(top_k=2, rebalance_every=21),
    RSIReversion(entry=40.0, exit=60.0, period=14),
)


@pytest.mark.parametrize("strategy", CASE_STRATEGIES, ids=lambda s: s.name)
def test_strategy_produces_fills_and_conserves_cash_on_gbm(strategy: Strategy) -> None:
    market = fixture_gbm()
    rec = make_backtest(strategy)(market)
    assert rec.fills, f"{strategy.name} produced no fills on fixture_gbm"
    invariants = {res.probe: res for res in check_invariants(rec, market)}
    assert invariants["L1-cash"].verdict == "PASS"


@pytest.mark.parametrize("strategy", CASE_STRATEGIES, ids=lambda s: s.name)
def test_strategy_certified_on_gbm(strategy: Strategy) -> None:
    cert = certify(make_backtest(strategy), fixture_gbm(), r=8, sweep=20)
    assert cert.verdict != "FAIL", f"{strategy.name} failed certification: {cert.failing()}"


# ---------------------------------------------------------------- edge & error handling


@pytest.mark.parametrize("strategy", CASE_STRATEGIES, ids=lambda s: s.name)
def test_decide_rejects_foreign_state(strategy: Strategy) -> None:
    with pytest.raises(TypeError):
        strategy.decide(object(), 0, ("AAA",))


def test_short_and_corrupt_series_do_not_raise() -> None:
    short = {"AAA": (100.0, 101.0)}
    corrupt = {
        "AAA": (100.0, math.nan, 102.0, math.inf, 0.0, 105.0),
        "BBB": (0.0,) * 6,
        "CCC": (100.0, 101.0, 102.0, 103.0, math.nan, 105.0),
    }
    long_corrupt = {"AAA": (0.0,) * 260, "BBB": (math.nan,) * 260}
    cfg = ExecutionConfig()

    for strat in (MACrossover(2, 4), RSIReversion(30.0, 60.0, period=3), Momentum12_1(1)):
        st_short = strat.prepare(short, cfg)
        assert strat.decide(st_short, 0, ("AAA",)) == {"AAA": 0.0}

        st_bad = strat.prepare(corrupt, cfg)
        for t in range(6):
            w = strat.decide(st_bad, t, ("AAA", "BBB", "CCC"))
            assert all(math.isfinite(v) and v >= 0.0 for v in w.values())

    st_mom = Momentum12_1(1).prepare(long_corrupt, cfg)
    assert Momentum12_1(1).decide(st_mom, 252, ("AAA", "BBB")) == {"AAA": 0.0, "BBB": 0.0}
