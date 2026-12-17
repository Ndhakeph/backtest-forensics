"""E1 (sequential cash update) and B1 (next-close execution) engine options."""

from __future__ import annotations

from btforensics.engine.config import ExecutionConfig
from btforensics.engine.fixtures import fixture_gbm
from btforensics.engine.run import make_backtest
from btforensics.engine.strategy import ZMeanReversion


def test_e1_sequential_cash_update_is_semantically_equal() -> None:
    market = fixture_gbm()
    ref = make_backtest(ZMeanReversion())(market)
    e1 = make_backtest(ZMeanReversion(), ExecutionConfig(cash_update="sequential"))(market)
    assert e1.decisions == ref.decisions
    for a, b in zip(ref.ledger, e1.ledger, strict=True):
        assert abs(a.cash - b.cash) <= 1e-6
        assert a.positions == b.positions


def test_e1_is_not_bit_identical_somewhere() -> None:
    market = fixture_gbm()
    ref = make_backtest(ZMeanReversion())(market)
    e1 = make_backtest(ZMeanReversion(), ExecutionConfig(cash_update="sequential"))(market)
    assert any(a.cash != b.cash for a, b in zip(ref.ledger, e1.ledger, strict=True))


def test_b1_next_close_fills_at_the_following_close() -> None:
    market = fixture_gbm()
    rec = make_backtest(ZMeanReversion(), ExecutionConfig(fill_timing="next_close"))(market)
    assert rec.fills
    for f in rec.fills:
        assert f.rule == "close"
        assert f.exec_time == (f.bar, 930)
        assert f.inputs == ("close",)
    decided = {(d.bar, d.symbol) for d in rec.decisions if d.weight > 0}
    assert all((f.bar - 1, f.symbol) in decided for f in rec.fills if f.side == 1)
