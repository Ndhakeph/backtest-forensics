"""The reference event loop: one function of (strategy, config, costs, cash) per market.

Per bar t, in this order:
1. corporate actions going ex at t: splits apply first (scaling held shares and the stop
   entry price, and removing holdings rounded to zero), then dividends credit held shares
   times the amount;
2. gap exits: a position entered before t whose stop or target the open itself crossed
   exits at the open (at the stop under mutant X1), before any new order, reading open[t]
   only;
3. open fills: orders decided at t-1 (next_open), or decided now (same_open, mutant T4);
   a symbol that gapped out at this open is not bought back at it;
4. intrabar exits: stops and targets touched inside [low, high] on positions entered
   before t, after the open trades, since the touch prints later in the day;
5. close fills when deciding and filling at close[t] (mutant X4); no same-bar re-entry;
6. the decision at the close, executed at the next open (next_open);
7. idle cash earns the aux "rf" rate, the published value unless mutant T6;
8. the ledger row, marked at the raw close.

Like ``Strategy.prepare``, the loop is NOT causal by construction; the certifier checks.
Corrupt data (NaN, zero, inf, negative prices) never raises: a non-finite or non-positive
price, equity or cap means no order, and NaN propagates to the ledger and metrics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal

from btforensics.costs import CostModel, FeeLine, IndiaDelivery
from btforensics.data import CLOSE_MIN, OPEN_MIN, Bars, Instant, Market
from btforensics.engine.adjust import adjustment_factors
from btforensics.engine.config import REFERENCE, ExecutionConfig
from btforensics.engine.record import (
    Backtest,
    Decision,
    Fill,
    FillRule,
    LedgerRow,
    Metrics,
    RunRecord,
)
from btforensics.engine.strategy import Strategy

TRADING_DAYS = 252.0  # true annualisation of the cash yield on business-daily bars
CAP_WINDOW = 20
STOP_INPUTS = ("open", "high", "low")
Side = Literal[1, -1]


def make_backtest(
    strategy: Strategy,
    cfg: ExecutionConfig = REFERENCE,
    costs: CostModel | None = None,
    initial_cash: float = 1_000_000.0,
) -> Backtest:
    """A ``Market -> RunRecord`` closure; ``costs`` defaults to ``IndiaDelivery()``."""
    model: CostModel = costs if costs is not None else IndiaDelivery()
    if not (math.isfinite(initial_cash) and initial_cash > 0):
        raise ValueError(f"initial_cash={initial_cash} must be finite and positive")

    def backtest(market: Market) -> RunRecord:
        return _Engine(market, strategy, cfg, model, initial_cash).run()

    return backtest


def _floor(x: float) -> int | None:
    """``floor(x)`` for finite x, else None (so NaN and inf never reach int conversion)."""
    return math.floor(x) if math.isfinite(x) else None


def _div(num: float, den: float) -> float:
    return num / den if den != 0 else math.nan


class _Engine:
    """Mutable book for one run. Built per call, so runs never share state."""

    def __init__(
        self,
        market: Market,
        strategy: Strategy,
        cfg: ExecutionConfig,
        costs: CostModel,
        initial_cash: float,
    ) -> None:
        if len(market) == 0:
            raise ValueError("cannot run a backtest on an empty market")
        self.m, self.strategy, self.cfg, self.costs = market, strategy, cfg, costs
        self.initial_cash = initial_cash
        self.symbols = market.symbols
        self.bars: dict[str, Bars] = {s: market.bars_of(s) for s in self.symbols}
        self.factor = {
            s: adjustment_factors(
                self.bars[s], [a for a in market.actions if a.symbol == s], cfg.adjustment
            )
            for s in self.symbols
        }
        self.rf = _rf_used(market, cfg.rf_from)
        self.slip = cfg.slippage_bps / 1e4
        self.cash = initial_cash
        self.held: dict[str, int] = {}
        self.entry: dict[str, tuple[int, float]] = {}  # symbol -> (entry bar, entry price)
        self.peak: dict[str, float] = {}  # symbol -> highest price since entry, for a trailing stop
        self.prev_equity = initial_cash
        self.decisions: list[Decision] = []
        self.fills: list[Fill] = []
        self.ledger: list[LedgerRow] = []
        self.dividends: list[tuple[int, str, float]] = []
        self.interest: list[tuple[int, float]] = []

    # ------------------------------------------------------------ the loop

    def run(self) -> RunRecord:
        adj_close = {
            s: tuple(c * f for c, f in zip(self.bars[s].close, self.factor[s], strict=True))
            for s in self.symbols
        }
        state = self.strategy.prepare(adj_close, self.cfg)
        timing = self.cfg.fill_timing
        pending: dict[str, float] | None = None
        for t in range(len(self.m)):
            self._actions(t)
            gapped = self._stops(t, at_open=True)
            if timing == "next_open" and pending is not None:
                self._rebalance(t, pending, "open", gapped)
            elif timing == "same_open":
                self._rebalance(t, self._decide(state, t, (t, OPEN_MIN)), "open", gapped)
            stopped = gapped | self._stops(t, at_open=False)
            if timing == "same_close":
                self._rebalance(t, self._decide(state, t, (t, CLOSE_MIN)), "close", stopped)
            elif timing == "next_close":
                if pending is not None:
                    self._rebalance(t, pending, "close", stopped)
                pending = self._decide(state, t, (t + 1, CLOSE_MIN))
            elif timing == "next_open":
                pending = self._decide(state, t, (t + 1, OPEN_MIN))
            self._cash_yield(t)
            self._mark(t)
        return RunRecord(
            decisions=tuple(self.decisions),
            fills=tuple(self.fills),
            ledger=tuple(self.ledger),
            metrics=self._metrics(),
            initial_cash=self.initial_cash,
            leverage_allowed=False,
            slippage_bps=self.cfg.slippage_bps,
            dividends=tuple(self.dividends),
            interest=tuple(self.interest),
        )

    def _decide(self, state: object, t: int, exec_time: Instant) -> dict[str, float]:
        raw = self.strategy.decide(state, t, self.symbols)
        weights: dict[str, float] = {}
        for s in self.symbols:
            w = float(raw.get(s, 0.0))
            if not (math.isfinite(w) and w >= 0):
                raise ValueError(f"weight {w} for {s} at bar {t}: long-only, finite")
            weights[s] = w
            self.decisions.append(Decision(t, s, w, exec_time))
        return weights

    def _actions(self, t: int) -> None:
        on_bar = [a for a in self.m.actions if a.ex_index == t]
        for action in on_bar:
            if action.kind != "split":
                continue
            s, held = action.symbol, self.held.get(action.symbol, 0)
            ratio = action.value
            scaled = _floor(held * ratio) if ratio > 0 else None
            if held and scaled is not None:
                if scaled > 0:
                    self.held[s] = scaled
                    bar, price = self.entry[s]
                    self.entry[s] = (bar, price / ratio)
                    self.peak[s] = self.peak.get(s, price) / ratio
                else:
                    self.held.pop(s, None)
                    self.entry.pop(s, None)
        for action in on_bar:
            if action.kind == "split":
                continue
            s, held = action.symbol, self.held.get(action.symbol, 0)
            if held and (credit := held * action.value) != 0:
                self.cash += credit
                self.dividends.append((t, s, credit))

    # ------------------------------------------------------------ orders and fills

    def _rebalance(
        self, t: int, weights: Mapping[str, float], rule: FillRule, blocked: frozenset[str]
    ) -> None:
        """Trade toward target weights at one reference price per symbol; sells first."""
        sells: list[tuple[str, int, float]] = []
        buys: list[tuple[str, int, float]] = []
        for s in self.symbols:
            ref = self._ref_price(s, t, rule)
            if ref is None:
                continue
            target = _floor(weights[s] * self.prev_equity / ref)
            if target is None:
                continue
            held = self.held.get(s, 0)
            if target < held:
                sells.append((s, held - target, ref))
            elif target > held and s not in blocked:
                buys.append((s, target - held, ref))
        exec_time = (t, OPEN_MIN if rule == "open" else CLOSE_MIN)
        inputs = ("open",) if rule == "open" else ("close",)
        for s, qty, ref in sells:
            self._fill(t, s, -1, qty, ref, rule, exec_time, inputs, capped=True)
        for s, qty, ref in buys:
            self._fill(t, s, 1, qty, ref, rule, exec_time, inputs, capped=True)

    def _ref_price(self, s: str, t: int, rule: FillRule) -> float | None:
        bars = self.bars[s]
        ref = bars.open[t] if rule == "open" else bars.close[t]
        if self.cfg.fill_series == "adjusted":
            ref *= self.factor[s][t]
        return ref if math.isfinite(ref) and ref > 0 else None

    def _price(self, s: str, t: int, side: Side, ref: float, rule: FillRule) -> float:
        if self.cfg.fill_price == "bar_best" and rule in ("open", "close"):
            bars = self.bars[s]
            return bars.low[t] if side == 1 else bars.high[t]
        if side == 1 or self.cfg.slippage_sign_bug:
            return ref * (1.0 + self.slip)
        return ref * (1.0 - self.slip)

    def _cap(self, s: str, t: int) -> int | None:
        """Participation cap in shares; None means unlimited (an infinite volume)."""
        volume = self.bars[s].volume
        if self.cfg.cap_volume == "same_bar":
            v = volume[t]
        else:
            window = volume[max(0, t - CAP_WINDOW) : t]
            if not window:
                return 0
            v = sum(window) / len(window)
        cap = self.cfg.participation * v
        if cap == math.inf:
            return None
        floored = _floor(cap)
        return max(floored, 0) if floored is not None else 0

    def _fees(self, t: int, side: Side, notional: float) -> tuple[tuple[FeeLine, ...], float]:
        fees = self.costs.fees(self.m.dates[t], "buy" if side == 1 else "sell", notional)
        return fees, float(sum((f.amount for f in fees), start=0))

    def _affordable(self, t: int, qty: int, price: float) -> int:
        """Largest buy quantity in ``[0, qty]`` whose notional plus fees fits in cash."""
        if qty <= 0:
            return 0

        def fits(q: int) -> bool:
            notional = q * price
            if not math.isfinite(notional):
                return False
            return notional + self._fees(t, 1, notional)[1] <= self.cash

        if fits(qty):
            return qty
        lo, hi = 0, qty
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if fits(mid):
                lo = mid
            else:
                hi = mid
        return lo

    def _fill(
        self,
        t: int,
        s: str,
        side: Side,
        ordered: int,
        ref: float,
        rule: FillRule,
        exec_time: Instant,
        inputs: tuple[str, ...],
        capped: bool,
    ) -> None:
        price = self._price(s, t, side, ref, rule)
        if not (math.isfinite(price) and price > 0):
            return
        qty = ordered
        if capped:
            cap = self._cap(s, t)
            qty = qty if cap is None else min(qty, cap)
        if side == 1 and self.cfg.size_with_costs:
            qty = self._affordable(t, qty, price)
        if qty <= 0:
            return
        notional = qty * price
        fees, fee_total = self._fees(t, side, notional)
        debit = fee_total if self.cfg.debit_fees else 0.0
        if self.cfg.cash_update == "sequential":
            if side == 1:
                self.cash = self.cash - notional - debit
            else:
                self.cash = self.cash + notional - debit
        elif side == 1:
            self.cash -= notional + debit
        else:
            self.cash += notional - debit
        if self.cfg.clamp_cash_at_zero and self.cash < 0:
            self.cash = 0.0
        before = self.held.get(s, 0)
        after = before + side * (ordered if self.cfg.position_from_ordered_qty else qty)
        if after > 0:
            self.held[s] = after
            if before <= 0:
                self.entry[s] = (t, price)
                self.peak[s] = price
        else:
            self.held.pop(s, None)
            self.entry.pop(s, None)
        self.fills.append(
            Fill(t, s, side, qty, ref, price, fees, fee_total, rule, exec_time, inputs)
        )

    # ------------------------------------------------------------ stops and targets

    def _stops(self, t: int, *, at_open: bool) -> frozenset[str]:
        """Exit whole positions entered before t whose stop or target the bar reached.

        ``at_open`` takes only exits the open itself triggers (a gap through a level);
        otherwise only exits touched inside the bar. Both are stamped at the open.
        """
        stop_pct, target_pct = self.cfg.stop_pct, self.cfg.target_pct
        if stop_pct is None and target_pct is None:
            return frozenset()
        stopped: set[str] = set()
        for s in self.symbols:
            held = self.held.get(s, 0)
            if held <= 0 or self.entry[s][0] >= t:
                continue
            entry = self.entry[s][1]
            bars = self.bars[s]
            stop_from = entry
            if self.cfg.stop_trail != "off":
                stop_from = max(entry, self.peak.get(s, entry))
                if self.cfg.stop_trail == "same_bar_high" and not at_open:
                    stop_from = max(stop_from, bars.high[t])
            stop = stop_from * (1 - stop_pct) if stop_pct is not None else None
            target = entry * (1 + target_pct) if target_pct is not None else None
            hit = (
                self._gap_exit(bars.open[t], stop, target)
                if at_open
                else self._touch(bars.high[t], bars.low[t], bars.close[t], stop, target)
            )
            if hit is None:
                continue
            rule, ref = hit
            self._fill(t, s, -1, held, ref, rule, (t, OPEN_MIN), STOP_INPUTS, capped=False)
            stopped.add(s)
        return frozenset(stopped)

    def _gap_exit(
        self, o: float, stop: float | None, target: float | None
    ) -> tuple[FillRule, float] | None:
        """An open through the stop (or target) exits at that open; reads the open only."""
        if stop is not None and o <= stop:
            return ("stop", stop if self.cfg.stop_fill == "at_stop" else o)
        if target is not None and o >= target:
            return ("target", o)
        return None

    def _touch(
        self, h: float, lo: float, cl: float, stop: float | None, target: float | None
    ) -> tuple[FillRule, float] | None:
        """A level inside [low, high] after an open between the levels exits at the level."""
        stop_hit = stop is not None and lo <= stop
        if stop_hit and self.cfg.stop_trigger == "close_confirmed":
            assert stop is not None
            stop_hit = cl < stop
        target_hit = target is not None and h >= target
        best = h if target is None or self.cfg.target_fill == "at_high" else target
        if stop_hit and target_hit and self.cfg.intrabar == "target_first":
            return ("target", best)  # optimistic resolution of an ambiguous bar
        if stop_hit:
            assert stop is not None
            return ("stop", stop)  # pessimistic: the stop wins when both are touched
        if target_hit:
            return ("target", best)
        return None

    # ------------------------------------------------------------ cash yield and ledger

    def _cash_yield(self, t: int) -> None:
        if self.rf is None or not self.cfg.cash_yield:
            return
        for _ in self.symbols if self.cfg.yield_per_symbol else (None,):
            credit = self.cash * self.rf[t] / TRADING_DAYS
            if credit != 0:
                self.cash += credit
                self.interest.append((t, credit))

    def _mark(self, t: int) -> None:
        equity = self.cash
        for s in self.symbols:
            if s in self.held:
                bars = self.bars[s]
                mark = bars.high[t] if self.cfg.mark_at == "high" else bars.close[t]
                equity += self.held[s] * mark
                if self.cfg.stop_trail != "off":
                    self.peak[s] = max(self.peak[s], bars.high[t])
        positions = tuple(sorted(self.held.items()))
        self.ledger.append(LedgerRow(t, self.cash, positions, equity))
        self.prev_equity = equity

    def _metrics(self) -> Metrics:
        ann = self.cfg.ann_factor
        rf = self.rf if self.rf is not None else (0.0,) * len(self.ledger)
        equity = [row.equity for row in self.ledger]
        prev = [self.initial_cash, *equity[:-1]]
        r = [_div(e, p) - 1.0 for e, p in zip(equity, prev, strict=True)]
        x = (
            [ri - rfi / ann for ri, rfi in zip(r, rf, strict=True)]
            if self.cfg.sharpe_on_excess
            else r
        )
        mean = sum(x) / len(x)
        denom = len(x) - self.cfg.sharpe_ddof
        sd = math.sqrt(sum((xi - mean) * (xi - mean) for xi in x) / denom) if denom > 0 else 0.0
        sharpe = mean / sd * math.sqrt(ann) if sd != 0 else 0.0
        peak = self.initial_cash if self.cfg.dd_peak == "initial_cash" else equity[0]
        mdd = 0.0
        for e in equity:
            peak = e if e > peak else peak
            dd = 1.0 - _div(e, peak) if peak > 0 else math.nan
            mdd = dd if dd > mdd else mdd
        growth = equity[-1] / self.initial_cash
        return Metrics(
            total_return=growth - 1.0,
            cagr=_cagr(growth, ann / len(equity)),
            sharpe=sharpe,
            max_drawdown=mdd,
            ann_factor=ann,
        )


def _cagr(growth: float, power: float) -> float:
    """Annualised growth; a non-positive final equity is a total loss, NaN stays NaN."""
    if growth > 0:
        try:
            return float(growth**power) - 1.0
        except OverflowError:
            return math.inf
    return -1.0 if growth <= 0 else math.nan


def _rf_used(market: Market, rf_from: str) -> tuple[float, ...] | None:
    """The rate applied at the close of each bar, or None when there is no aux "rf".

    ``published``: values[i] for the highest i <= t whose known_at <= (t, close), else 0.
    ``auction_date``: values[t], even when it is published after the close (mutant T6).
    """
    series = next((a for a in market.aux if a.name == "rf"), None)
    if series is None:
        return None
    if rf_from == "auction_date":
        return series.values
    out: list[float] = []
    for t in range(len(market)):
        now = (t, CLOSE_MIN)
        out.append(
            next((series.values[i] for i in range(t, -1, -1) if series.known_at[i] <= now), 0.0)
        )
    return tuple(out)
