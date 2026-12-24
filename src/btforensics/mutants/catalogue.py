"""The mutant catalogue: planted defects, controls, and four survivors by design.

Each row is a market and a backtest, both built on demand, plus the verdict and the exact
set of failing probes the certifier should report. The 36 FAIL rows are planted defects:
18 original, plus R1 to R18, which got past an earlier version of the certifier and were
found by adversarial review or by a blind test. Fifteen rows must pass: B1 and C0a to C11
are controls (C2, C3, C7 and C11 put corporate actions or an auxiliary series in front of
the clean engine; C4 and C5 exercise metric conventions; C6 holds it to the fee schedule;
C8 to C10 are honest engines an earlier version accused or could have), and E1 is an
equivalent mutant; a FAIL on any of the fifteen is a false alarm. T7, T8, T9 and K1 are
real defects that this certifier cannot see, kept to state its limits honestly.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

from btforensics.costs import CostModel, FlatBps, IndiaDelivery
from btforensics.data import CLOSE_MIN, OPEN_MIN, AuxSeries, Bars, Market
from btforensics.engine import (
    REFERENCE,
    Backtest,
    Decision,
    ExecutionConfig,
    Fill,
    FillRule,
    LedgerRow,
    Metrics,
    RunRecord,
    ZMeanReversion,
    adjustment_factors,
    forward_causal,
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
from btforensics.engine.strategies import RSIReversion
from btforensics.engine.strategy import Series
from btforensics.integrity.invariants import recompute_metrics

MutantClass = Literal[
    "temporal", "ledger", "execution", "metric", "equivalent", "control", "boundary", "blind-spot"
]


@dataclass(frozen=True, slots=True)
class Mutant:
    """One catalogue row; ``why`` states the expected mechanism in one sentence."""

    id: str
    cls: MutantClass
    title: str
    why: str
    expected: Literal["PASS", "FAIL"]
    expected_probes: frozenset[str]
    market: Callable[[], Market]
    backtest: Callable[[], Backtest]
    reviewer_found: bool = False
    costs: CostModel | None = None  # the fee schedule the row is held to, if any


def _adjusted_closes(market: Market) -> dict[str, Series]:
    return {
        s: forward_causal(market.bars_of(s), [a for a in market.actions if a.symbol == s])
        for s in market.symbols
    }


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    """T7: a full-sample z-score strategy that reads a frame captured at construction.

    ``prepare`` ignores the series the engine passes and uses the adjusted closes of
    ``fixture_gbm()`` captured when the strategy was built, so no perturbation of the
    ``Market`` handed to the backtest can reach its decisions.
    """

    inner: ZMeanReversion = field(default_factory=ZMeanReversion)
    frame: Mapping[str, Series] = field(default_factory=lambda: _adjusted_closes(fixture_gbm()))
    name: str = "captured_frame"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> object:
        return self.inner.prepare(self.frame, cfg)

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> Mapping[str, float]:
        return self.inner.decide(state, t, symbols)


def vendor_adjusted() -> Market:
    """K1: ``fixture_split`` with AAA back-adjusted by the vendor and every action dropped."""
    market = fixture_split()
    aaa = market.bars_of("AAA")
    k = adjustment_factors(
        aaa, [a for a in market.actions if a.symbol == "AAA"], "full_sample_back"
    )

    def scaled(col: tuple[float, ...]) -> tuple[float, ...]:
        return tuple(x * f for x, f in zip(col, k, strict=True))

    adjusted = Bars(
        open=scaled(aaa.open),
        high=scaled(aaa.high),
        low=scaled(aaa.low),
        close=scaled(aaa.close),
        volume=aaa.volume,
    )
    bars = tuple(
        adjusted if s == "AAA" else b for s, b in zip(market.symbols, market.bars, strict=True)
    )
    return replace(market, bars=bars, actions=())


def _zmr(cfg: ExecutionConfig = REFERENCE, cash: float = 1_000_000.0) -> Callable[[], Backtest]:
    def build() -> Backtest:
        return make_backtest(ZMeanReversion(), cfg, initial_cash=cash)

    return build


def _captured() -> Backtest:
    return make_backtest(CapturedFrame(), ExecutionConfig(zscore="full_sample"))


@dataclass(frozen=True, slots=True)
class FirstFillLeak:
    """R5: enters on ``enter_bar`` at same_open only if close[ff] > close[ff - 1]."""

    enter_bar: int = 298
    symbol: str = "AAA"
    name: str = "first_fill_leak"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> bool:
        series = adj_close[self.symbol]
        b = self.enter_bar
        return (
            len(series) > b
            and b > 0
            and math.isfinite(series[b])
            and math.isfinite(series[b - 1])
            and series[b] > series[b - 1]
        )

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        w = 1.0 if bool(state) and t >= self.enter_bar else 0.0
        return {s: (w if s == self.symbol else 0.0) for s in symbols}


def _first_fill_market() -> Market:
    """``fixture_gbm`` with bar 298 of AAA shaped so close[298] sits just above open[298]."""
    base = fixture_gbm()
    b = 298
    prev = base.bars_of("AAA").close[b - 1]
    return base.with_values(
        {
            ("bar", "AAA", "open", b): prev,
            ("bar", "AAA", "high", b): prev * 1.002,
            ("bar", "AAA", "low", b): prev * 0.90,
            ("bar", "AAA", "close", b): prev * 1.001,
        }
    )


def _first_fill_backtest() -> Backtest:
    return make_backtest(FirstFillLeak(), ExecutionConfig(fill_timing="same_open"))


def _x4_no_decisions() -> Backtest:
    inner = make_backtest(ZMeanReversion(), ExecutionConfig(fill_timing="same_close"))

    def wrapped(market: Market) -> RunRecord:
        return replace(inner(market), decisions=())

    return wrapped


def _declaring(inner: Backtest, weight: float) -> Backtest:
    """``inner`` with its real decisions replaced by one constant weight on every bar."""

    def wrapped(market: Market) -> RunRecord:
        decisions = tuple(
            Decision(t, s, weight, (t, CLOSE_MIN))
            for t in range(len(market))
            for s in market.symbols
        )
        return replace(inner(market), decisions=decisions)

    return wrapped


def _x4_dummy_decisions() -> Backtest:
    return _declaring(
        make_backtest(ZMeanReversion(), ExecutionConfig(fill_timing="same_close")), 0.0
    )


@dataclass(frozen=True, slots=True)
class ConstantWeights:
    """Every symbol at ``weight`` on every bar, so positions run through every action."""

    weight: float = 0.2
    name: str = "constant_weights"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> None:
        return None

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        return dict.fromkeys(symbols, self.weight)


@dataclass(frozen=True, slots=True)
class EnterOnUpClose:
    """T8's engine: each symbol goes to ``weight`` for good at its first up close from bar 30."""

    weight: float = 0.2
    start: int = 30
    name: str = "enter_on_up_close"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> object:
        return {
            s: next((t for t in range(self.start, len(c)) if c[t] > c[t - 1]), len(c))
            for s, c in adj_close.items()
        }

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        assert isinstance(state, dict)
        return {s: (self.weight if t >= state[s] else 0.0) for s in symbols}


def _withheld_close_order() -> Backtest:
    return _declaring(
        make_backtest(EnterOnUpClose(), ExecutionConfig(fill_timing="same_close")), 0.2
    )


def _double_dividends() -> Backtest:
    inner = make_backtest(ConstantWeights())

    def wrapped(market: Market) -> RunRecord:
        actions = tuple(
            replace(a, value=a.value * 2) if a.kind == "dividend" else a for a in market.actions
        )
        return inner(replace(market, actions=actions))

    return wrapped


def _unpaid_slippage() -> Backtest:
    inner = make_backtest(ZMeanReversion(), ExecutionConfig(slippage_bps=0.0))
    return lambda market: replace(inner(market), slippage_bps=5.0)


@dataclass(frozen=True, slots=True)
class BurnInFilter:
    """R10: five-day reversion that skips the first ``burn`` bars unless they end well.

    The filter compares close[burn - 1] with close[20], so every decision before ``burn``
    reads the future. On ``fixture_regime`` it keeps the book flat through the bad stretch,
    so the leak ends before the first fill.
    """

    burn: int = 100
    name: str = "burn_in_filter"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> object:
        return adj_close

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        assert isinstance(state, dict)

        def wanted(c: Series) -> bool:
            if t < 20 or not c[t] < c[t - 5]:
                return False
            return t >= self.burn or (len(c) >= self.burn and c[self.burn - 1] > 1.25 * c[20])

        return {s: (0.2 if wanted(state[s]) else 0.0) for s in symbols}


def _with_own_metrics(rec: RunRecord, market: Market) -> RunRecord:
    """``rec`` reporting exactly what its own ledger gives, so M-recompute cannot object."""
    m = recompute_metrics(rec, market)
    sharpe = m.get("sharpe", 0.0)
    return replace(
        rec,
        metrics=Metrics(m["total_return"], m["cagr"], sharpe, m["max_drawdown"], m["ann_factor"]),
    )


def sparse_ledger(every: int = 21) -> Backtest:
    """R12: an honest engine that keeps only every 21st ledger row, metrics to match."""
    inner = make_backtest(RSI)

    def wrapped(market: Market) -> RunRecord:
        rec = inner(market)
        return _with_own_metrics(replace(rec, ledger=rec.ledger[::every]), market)

    return wrapped


def hidden_fill_bars() -> Backtest:
    """R13: R6 with the ledger rows of every bar that traded left out."""
    inner = _x4_dummy_decisions()

    def wrapped(market: Market) -> RunRecord:
        rec = inner(market)
        traded = {f.bar for f in rec.fills}
        rows = tuple(x for x in rec.ledger if x.bar not in traded) or rec.ledger[-1:]
        return _with_own_metrics(replace(rec, ledger=rows), market)

    return wrapped


def intraday(weight: float) -> Backtest:
    """Buys every symbol that fell yesterday at the open and sells it at the close.

    With five symbols, ``weight`` 1.0 buys up to five times equity (R15); 0.19 is solvent.
    """
    slip, costs = 5.0 / 1e4, IndiaDelivery()

    def backtest(market: Market) -> RunRecord:
        cash = equity = 1_000_000.0
        decisions: list[Decision] = []
        fills: list[Fill] = []
        ledger: list[LedgerRow] = []

        def trade(t: int, s: str, side: Literal[1, -1], qty: int, ref: float) -> float:
            rule: FillRule = "open" if side == 1 else "close"
            price = ref * (1 + side * slip)
            fees = costs.fees(market.dates[t], "buy" if side == 1 else "sell", qty * price)
            total = float(sum(x.amount for x in fees))
            at = (t, OPEN_MIN if side == 1 else CLOSE_MIN)
            fills.append(Fill(t, s, side, qty, ref, price, fees, total, rule, at, (rule,)))
            return -side * qty * price - total

        wanted: tuple[str, ...] = ()
        for t in range(len(market)):
            held: dict[str, int] = {}
            for s in wanted:
                ref = market.bars_of(s).open[t]
                qty = int(weight * equity / ref) if 0 < ref < math.inf and equity > 0 else 0
                if qty:
                    cash += trade(t, s, 1, qty, ref)
                    held[s] = qty
            for s, qty in list(held.items()):
                ref = market.bars_of(s).close[t]
                if 0 < ref < math.inf:
                    cash += trade(t, s, -1, qty, ref)
                    del held[s]
            equity = cash + sum(q * market.bars_of(s).close[t] for s, q in held.items())
            ledger.append(LedgerRow(t, cash, tuple(sorted(held.items())), equity))
            closes = {s: market.bars_of(s).close for s in market.symbols}
            wanted = tuple(s for s, c in closes.items() if t and c[t] < c[t - 1])
            for s in market.symbols:
                decisions.append(Decision(t, s, weight if s in wanted else 0.0, (t + 1, OPEN_MIN)))
                decisions.append(Decision(t, s, 0.0, (t + 1, CLOSE_MIN)))
        zero = Metrics(0.0, 0.0, 0.0, 0.0, 252.0)
        rec = RunRecord(
            tuple(decisions), tuple(fills), tuple(ledger), zero, 1_000_000.0, False, 5.0, (), ()
        )
        return _with_own_metrics(rec, market)

    return backtest


def _no_dangling_decision() -> Backtest:
    """C8: the reference engine without the last decision, which no bar is left to fill."""
    inner = make_backtest(ZMeanReversion())

    def wrapped(market: Market) -> RunRecord:
        rec = inner(market)
        kept = tuple(d for d in rec.decisions if d.exec_time[0] < len(market))
        return replace(rec, decisions=kept)

    return wrapped


def _dropped_orders() -> Backtest:
    """T9: declares 20% in every symbol but never sends the orders for the last one."""
    inner = make_backtest(ConstantWeights())

    def wrapped(market: Market) -> RunRecord:
        quiet = len(market.symbols) - 1
        shut = replace(market.bars[quiet], volume=(0.0,) * len(market))  # no volume, no fill
        return inner(replace(market, bars=(*market.bars[:quiet], shut)))

    return wrapped


@dataclass(frozen=True, slots=True)
class FlowSign:
    """Holds every symbol while a published series is above zero, read ``lag`` bars back."""

    values: tuple[float, ...]
    lag: int
    name: str = "flow_sign"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> None:
        return None

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        on = t >= self.lag and self.values[t - self.lag] > 0
        return dict.fromkeys(symbols, 0.2 if on else 0.0)


def fixture_flow() -> Market:
    """``fixture_gbm`` with a random series for each day, published after that day's close."""
    market = fixture_gbm()
    rng = random.Random(3)
    n = len(market)
    values = tuple(rng.gauss(0.0, 1.0) for _ in range(n))
    # 10:00 the next morning, after the open that a decision at this close would trade at.
    known = tuple((t + 1, 600) for t in range(n))
    return replace(market, aux=(AuxSeries("flow", values, known),))


def _on_flow(lag: int) -> Backtest:
    return lambda market: make_backtest(FlowSign(market.aux[0].values, lag))(market)


RSI = RSIReversion(30, 60)
LEAK = frozenset({"F-future", "F-truncate", "F-samebar", "F-sweep"})
NONE: frozenset[str] = frozenset()
C = ExecutionConfig


def _fail(
    mid: str,
    cls: MutantClass,
    title: str,
    why: str,
    probes: frozenset[str] | set[str],
    market: Callable[[], Market],
    backtest: Callable[[], Backtest],
    *,
    reviewer: bool = False,
    costs: CostModel | None = None,
) -> Mutant:
    return Mutant(
        mid, cls, title, why, "FAIL", frozenset(probes), market, backtest, reviewer, costs
    )


def _pass(
    mid: str,
    cls: MutantClass,
    title: str,
    why: str,
    market: Callable[[], Market],
    backtest: Callable[[], Backtest],
    *,
    costs: CostModel | None = None,
) -> Mutant:
    return Mutant(mid, cls, title, why, "PASS", NONE, market, backtest, costs=costs)


CATALOGUE: tuple[Mutant, ...] = (
    _fail(
        "T1",
        "temporal",
        "signal shifted one bar early",
        "the return at t uses close[t+1], so corrupting or cutting the future changes past "
        "decisions",
        LEAK,
        fixture_gbm,
        _zmr(C(signal_shift=-1)),
    ),
    _fail(
        "T2",
        "temporal",
        "centred z-score window",
        "half the window lies after t, so later closes move the decision at t",
        LEAK,
        fixture_gbm,
        _zmr(C(window="centred")),
    ),
    _fail(
        "T3",
        "temporal",
        "full-sample z-score",
        "the mean and deviation span the whole series, so every later close reaches every decision",
        LEAK,
        fixture_gbm,
        _zmr(C(zscore="full_sample")),
    ),
    _fail(
        "T4",
        "temporal",
        "decide at the close, fill at the same open",
        "the order fills at open[t] but was decided from close[t], which prints later; only a "
        "time-stamped comparison at the fill instant sees it",
        {"F-sweep", "F-samebar"},
        fixture_gbm,
        _zmr(C(fill_timing="same_open")),
    ),
    _fail(
        "X4",
        "temporal",
        "decide at the close, fill at the same close",
        "the decision reads the very print it executes at, which a bar-indexed suffix check "
        "treats as the past",
        {"F-sweep", "F-samebar"},
        fixture_gbm,
        _zmr(C(fill_timing="same_close")),
    ),
    _fail(
        "T5",
        "temporal",
        "full-sample back adjustment",
        "the vendor factor divides pre-split prices by a split not yet announced (and scales "
        "them by a dividend using a later close); which probe fails depends on the fixture's "
        "price level against the Rs 50 filter: from Rs 120 the adjusted prices sit under it "
        "until the announcement, so F-actions and F-truncate fail, while from Rs 600 they "
        "clear it and only F-future does",
        {"F-sweep", "F-actions", "F-truncate"},
        fixture_split,
        _zmr(C(adjustment="full_sample_back")),
    ),
    _fail(
        "T6",
        "temporal",
        "risk-free rate by auction date",
        "cash accrues the rate dated to bar i before it is published, so perturbing a later "
        "print changes an earlier ledger row",
        {"F-aux", "L7-income", "M-recompute"},
        fixture_rate,
        _zmr(C(rf_from="auction_date")),
    ),
    _fail(
        "L1",
        "ledger",
        "fees never debited",
        "cash no longer equals initial cash minus notional and fees, so the cash identity breaks",
        {"L1-cash"},
        fixture_gbm,
        _zmr(C(debit_fees=False)),
    ),
    _fail(
        "L2",
        "ledger",
        "slippage sign flipped",
        "buys fill below and sells above the reference price, which no real execution grants",
        {"L6-adverse"},
        fixture_gbm,
        _zmr(C(slippage_sign_bug=True)),
    ),
    _fail(
        "L3",
        "ledger",
        "sizing ignores costs",
        "orders sized to the full equity leave no room for fees and slippage, so cash goes "
        "negative",
        {"L3-solvency"},
        fixture_gbm,
        _zmr(C(size_with_costs=False)),
    ),
    _fail(
        "L4",
        "ledger",
        "negative cash clamped to zero",
        "the clamp hides the overdraft by creating money, so the cash identity breaks",
        {"L1-cash"},
        fixture_gbm,
        _zmr(C(size_with_costs=False, clamp_cash_at_zero=True)),
    ),
    _fail(
        "L5",
        "ledger",
        "position from ordered quantity",
        "the book records what was ordered, not what the volume cap let fill",
        {"L5-position"},
        fixture_gbm,
        _zmr(C(position_from_ordered_qty=True)),
    ),
    _fail(
        "X1",
        "execution",
        "stop fills at the stop through a gap",
        "a bar that gaps below the stop never trades at the stop price, so the fill lies "
        "outside the bar's range",
        {"L4-range"},
        fixture_stops,
        _zmr(replace(STOPS_CONFIG, stop_fill="at_stop")),
    ),
    _fail(
        "X2",
        "execution",
        "fill at the bar's best price",
        "buying at the low needs the low, which prints at the close, and it beats the "
        "reference price",
        {"F-sweep", "F-samebar", "L6-adverse"},
        fixture_gbm,
        _zmr(C(fill_price="bar_best")),
    ),
    _fail(
        "X3",
        "execution",
        "fill on the adjusted series",
        "forward adjustment leaves prices unchanged before the split and multiplies them by "
        "five after it, so from the split on the adjusted open is a price AAA never traded at",
        {"L4-range"},
        fixture_split,
        _zmr(C(fill_series="adjusted")),
    ),
    _fail(
        "X5",
        "execution",
        "volume cap from the same bar",
        "the cap reads volume[t], known only at the close, to size a fill at the open",
        {"F-sweep", "F-samebar"},
        fixture_gbm,
        _zmr(C(cap_volume="same_bar"), cash=5e9),
    ),
    _fail(
        "M1",
        "metric",
        "annualised with 365 on trading days",
        "the reported Sharpe and volatility differ from the ones recomputed with the true "
        "factor of 252",
        {"M-recompute"},
        fixture_gbm,
        _zmr(C(ann_factor=365.0)),
    ),
    _fail(
        "M2",
        "metric",
        "Sharpe on total, not excess, returns",
        "with a non-zero rate the reported Sharpe differs from the recomputed excess-return Sharpe",
        {"M-recompute"},
        fixture_rate,
        _zmr(C(sharpe_on_excess=False)),
    ),
    _pass(
        "E1",
        "equivalent",
        "cash updated in two steps",
        "the same arithmetic in another order is causal, so a run compared with itself is "
        "identical",
        fixture_gbm,
        _zmr(C(cash_update="sequential")),
    ),
    _pass(
        "B1",
        "boundary",
        "decide at the close, fill at the next close",
        "the decision uses only data printed before its fill instant, which is legitimate",
        fixture_gbm,
        _zmr(C(fill_timing="next_close")),
    ),
    _pass(
        "C0a",
        "control",
        "reference engine on GBM",
        "the clean engine reads nothing it should not",
        fixture_gbm,
        _zmr(),
    ),
    _pass(
        "C0b",
        "control",
        "reference engine on a regime switch",
        "the clean engine reads nothing it should not",
        fixture_regime,
        _zmr(),
    ),
    _pass(
        "C1",
        "control",
        "reference engine with stops through a gap",
        "gap-aware stops fill at the open the bar actually printed",
        fixture_stops,
        _zmr(STOPS_CONFIG),
    ),
    _pass(
        "C2",
        "control",
        "reference engine on a split and a dividend",
        "the clean engine adjusts only by actions already announced, so the corporate-action "
        "probe sees nothing",
        fixture_split,
        _zmr(),
    ),
    _pass(
        "C3",
        "control",
        "reference engine on a stepped risk-free rate",
        "the clean engine accrues only rates already published, so the auxiliary-series probe "
        "sees nothing",
        fixture_rate,
        _zmr(),
    ),
    _pass(
        "T7",
        "blind-spot",
        "full-sample z-score on a captured frame",
        "the strategy reads a frame captured outside Market, so no black-box perturbation "
        "reaches it; the contract Backtest = Callable[[Market], RunRecord] exists to forbid "
        "this",
        fixture_gbm,
        _captured,
    ),
    _pass(
        "K1",
        "blind-spot",
        "vendor back-adjusted input",
        "the vendor adjusted the data before the engine saw it, so no perturbation of Market "
        "reaches it; the loader catches it instead (check_raw: every split must show its raw "
        "price jump, which adjusted data lacks)",
        vendor_adjusted,
        _zmr(),
    ),
    _fail(
        "R1",
        "execution",
        "close fills sized by same-bar volume",
        "found by an independent reviewer (18 Dec 2026): close fills read volume[t], which is "
        "not in close's declared inputs, so perturbing U_close moves them",
        {"F-sweep", "F-samebar"},
        fixture_gbm,
        _zmr(C(fill_timing="next_close", cap_volume="same_bar"), cash=5e9),
        reviewer=True,
    ),
    _fail(
        "R2",
        "execution",
        "stop confirmed by the same-bar close",
        "found by an independent reviewer (18 Dec 2026): an intrabar stop fires only when "
        "close[t] < stop, reading close[t] outside stop's declared inputs",
        {"F-sweep", "F-samebar"},
        fixture_stops,
        _zmr(replace(STOPS_CONFIG, stop_trigger="close_confirmed")),
        reviewer=True,
    ),
    _fail(
        "R3",
        "temporal",
        "same-close fill with decisions stripped",
        "found by an independent reviewer (18 Dec 2026): X4 without decisions evades F-samebar "
        "on close fills, so D-declared requires a prior decision for every open or close fill",
        {"D-declared"},
        fixture_gbm,
        _x4_no_decisions,
        reviewer=True,
    ),
    _fail(
        "R4",
        "ledger",
        "positions marked to market at the bar high",
        "found by an independent reviewer (18 Dec 2026): ledger equity marks holdings at "
        "high[t] and metrics follow that equity, so only L-equity catches the inflation",
        {"L-equity"},
        fixture_gbm,
        _zmr(C(mark_at="high")),
        reviewer=True,
    ),
    _fail(
        "R5",
        "temporal",
        "first-fill-bar same-open leak",
        "found by an independent reviewer (18 Dec 2026): enters on the first fill bar ff by "
        "reading close[ff], which sampling from [ff + 1, n - 1] missed deterministically",
        {"F-sweep", "F-samebar"},
        _first_fill_market,
        _first_fill_backtest,
        reviewer=True,
    ),
    _pass(
        "C4",
        "control",
        "reference engine with sample-sd (ddof=1) Sharpe",
        "ddof=1 Sharpe is a reporting convention, not a defect, so M-recompute accepts it",
        fixture_gbm,
        _zmr(C(sharpe_ddof=1)),
    ),
    _pass(
        "C5",
        "control",
        "reference engine with initial-cash drawdown peak",
        "starting the drawdown peak at initial cash is a reporting convention, not a defect, "
        "so M-recompute accepts it",
        fixture_gbm,
        _zmr(C(dd_peak="initial_cash")),
    ),
    _fail(
        "R6",
        "temporal",
        "same-close fill behind constant declared decisions",
        "found by an independent reviewer (18 Dec 2026): X4 with its decisions replaced by a "
        "constant weight has a prior decision for every fill, so D-declared also requires each "
        "fill to move the position toward the weight in force",
        {"D-declared"},
        fixture_gbm,
        _x4_dummy_decisions,
        reviewer=True,
    ),
    _fail(
        "R7",
        "ledger",
        "dividends credited at twice the declared amount",
        "found by a blind test (24 Dec 2026): the cash identity replays whatever the record "
        "says was credited, so L7-income recomputes dividends from the market's own actions",
        {"L7-income"},
        fixture_split,
        _double_dividends,
        reviewer=True,
    ),
    _fail(
        "R8",
        "execution",
        "slippage declared but not paid",
        "found by a blind test (24 Dec 2026): fills at the exact reference price are not "
        "favourable, so L6-adverse also requires the slippage the record declares",
        {"L6-adverse"},
        fixture_gbm,
        _unpaid_slippage,
        reviewer=True,
    ),
    _fail(
        "R9",
        "ledger",
        "no fees charged, held to the fee schedule",
        "found by a blind test (24 Dec 2026): a backtest that charges nothing balances, so "
        "L2-fees compares each fill with the dated schedule when one is given",
        {"L2-fees"},
        fixture_gbm,
        lambda: make_backtest(ZMeanReversion(), costs=FlatBps(0.0)),
        reviewer=True,
        costs=IndiaDelivery(),
    ),
    _pass(
        "C6",
        "control",
        "reference engine held to the fee schedule",
        "the clean engine pays the dated schedule on every fill, so L2-fees sees nothing",
        fixture_gbm,
        _zmr(),
        costs=IndiaDelivery(),
    ),
    _pass(
        "C7",
        "control",
        "constant weights through a split and a dividend",
        "every position is held into the split and the ex-date, so L5-position, L7-income and "
        "D-declared are all live on an honest book",
        fixture_split,
        lambda: make_backtest(ConstantWeights()),
    ),
    _fail(
        "R10",
        "temporal",
        "filter fitted on a burn-in period it also trades",
        "found by an adversarial review (24 Dec 2026): the leak ends before the first fill, "
        "where no sampled cut ever lands, so F-sweep starts at bar 0",
        {"F-sweep"},
        fixture_regime,
        lambda: make_backtest(BurnInFilter()),
        reviewer=True,
    ),
    _fail(
        "R11",
        "execution",
        "trailing stop lifted by the same bar's high",
        "found by an adversarial review (24 Dec 2026): a stop may read the high to know it was "
        "touched, not to set its level, so moving only the high must not move its price",
        {"F-samebar", "L4-range"},
        fixture_gbm,
        lambda: make_backtest(RSI, C(stop_pct=0.01, stop_trail="same_bar_high")),
        reviewer=True,
    ),
    _fail(
        "R12",
        "ledger",
        "ledger kept only on every 21st bar",
        "found by an adversarial review (24 Dec 2026): the metrics match the short ledger, so "
        "L-equity requires a row for every bar",
        {"D-declared", "L-equity"},
        fixture_gbm,
        sparse_ledger,
        reviewer=True,
    ),
    _fail(
        "R13",
        "ledger",
        "ledger rows left out on the bars that traded",
        "found by an adversarial review (24 Dec 2026): R6 without its fill bars skipped the "
        "comparison with the declared weight, so a fill on a bar with no row now fails",
        {"D-declared", "L-equity"},
        fixture_gbm,
        hidden_fill_bars,
        reviewer=True,
    ),
    _fail(
        "R14",
        "ledger",
        "cash interest credited once per symbol",
        "found by an adversarial review (24 Dec 2026): each credit is within the daily limit, "
        "their sum is not, so L7-income adds up the credits of a bar",
        {"L7-income"},
        fixture_rate,
        lambda: make_backtest(RSI, C(yield_per_symbol=True)),
        reviewer=True,
    ),
    _fail(
        "R15",
        "ledger",
        "five times equity bought at the open, sold at the close",
        "found by an adversarial review (24 Dec 2026): cash is positive at every close, so "
        "L3-solvency also replays it through the day",
        {"L3-solvency"},
        fixture_gbm,
        lambda: intraday(1.0),
        reviewer=True,
    ),
    _fail(
        "R16",
        "execution",
        "profit target filled at the day's high",
        "found by a second blind test (24 Dec 2026): the fill is inside the bar, but its price "
        "follows the high instead of the level",
        {"F-samebar"},
        fixture_gbm,
        lambda: make_backtest(RSI, C(stop_pct=0.06, target_pct=0.02, target_fill="at_high")),
        reviewer=True,
    ),
    _fail(
        "R17",
        "temporal",
        "flow data used on the day before it is published",
        "found by a second blind test (24 Dec 2026): the rule reads only the sign, which a "
        "positive factor never changes, so F-aux also turns signs",
        {"F-aux", "F-sweep"},
        fixture_flow,
        lambda: _on_flow(0),
        reviewer=True,
    ),
    _fail(
        "R18",
        "execution",
        "orders larger than the bar's whole volume",
        "found by a second blind test (24 Dec 2026): nothing compared the size of a fill with "
        "the volume that traded",
        {"L4-range"},
        fixture_gbm,
        _zmr(C(participation=1e6), cash=1e12),
        reviewer=True,
    ),
    _pass(
        "C8",
        "control",
        "reference engine without the last, unfillable decision",
        "an engine need not declare an order for a bar that does not exist",
        fixture_gbm,
        _no_dangling_decision,
    ),
    _pass(
        "C9",
        "control",
        "next-close fills with stops and targets",
        "a stop touched earlier in the day changes what the close trades, which is not a leak",
        fixture_gbm,
        lambda: make_backtest(RSI, C(fill_timing="next_close", stop_pct=0.03, target_pct=0.06)),
    ),
    _pass(
        "C10",
        "control",
        "trailing stop on earlier highs, with a target",
        "the stop's level uses highs up to the previous bar, which is known at the open",
        fixture_gbm,
        lambda: make_backtest(RSI, C(stop_pct=0.02, target_pct=0.04, stop_trail="prior_high")),
    ),
    _pass(
        "C11",
        "control",
        "flow data used after it is published",
        "the honest twin of R17: the rule reads the sign of the last published value",
        fixture_flow,
        lambda: _on_flow(1),
    ),
    _pass(
        "T9",
        "blind-spot",
        "an affordable order that is never sent",
        "the record declares 20% in every symbol but one symbol never trades; a missing fill "
        "looks the same as one the volume cap or the cash refused",
        fixture_gbm,
        _dropped_orders,
    ),
    _pass(
        "T8",
        "blind-spot",
        "close order withheld by its own close",
        "the record declares a standing 20% order but the engine waits for an up close to fill "
        "it; a close fill may read the close, so its timing cannot be told from a cash or "
        "volume limit",
        fixture_gbm,
        _withheld_close_order,
    ),
)
