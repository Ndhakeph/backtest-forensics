"""The mutant catalogue: planted defects, controls, and two survivors by design.

Each row is a market and a backtest, both built on demand, plus the verdict and the exact
set of failing probes the certifier should report. The 23 FAIL rows are planted defects
(18 original plus 5 reviewer-found rows R1 to R5). Nine rows must pass: B1 and C0a to C5
are controls (C2 and C3 put corporate actions and an auxiliary rate in front of the clean
engine; C4 and C5 exercise metric conventions), and E1 is an equivalent mutant; a FAIL on
any of the nine is a false alarm. T7 and K1 are real leaks that a black-box certifier
cannot see, kept to state its limits honestly.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

from btforensics.data import Bars, Market
from btforensics.engine import (
    REFERENCE,
    Backtest,
    ExecutionConfig,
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
from btforensics.engine.strategy import Series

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


LEAK = frozenset({"F-future", "F-truncate", "F-samebar"})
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
) -> Mutant:
    return Mutant(mid, cls, title, why, "FAIL", frozenset(probes), market, backtest, reviewer)


def _pass(
    mid: str,
    cls: MutantClass,
    title: str,
    why: str,
    market: Callable[[], Market],
    backtest: Callable[[], Backtest],
) -> Mutant:
    return Mutant(mid, cls, title, why, "PASS", NONE, market, backtest)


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
        {"F-samebar"},
        fixture_gbm,
        _zmr(C(fill_timing="same_open")),
    ),
    _fail(
        "X4",
        "temporal",
        "decide at the close, fill at the same close",
        "the decision reads the very print it executes at, which a bar-indexed suffix check "
        "treats as the past",
        {"F-samebar"},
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
        {"F-actions", "F-truncate"},
        fixture_split,
        _zmr(C(adjustment="full_sample_back")),
    ),
    _fail(
        "T6",
        "temporal",
        "risk-free rate by auction date",
        "cash accrues the rate dated to bar i before it is published, so perturbing a later "
        "print changes an earlier ledger row",
        {"F-aux", "M-recompute"},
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
        {"F-samebar", "L6-adverse"},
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
        {"F-samebar"},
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
        {"F-samebar"},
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
        {"F-samebar"},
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
        {"F-samebar"},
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
)
