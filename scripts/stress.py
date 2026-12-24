"""Stress the certifier with backtests outside the mutant catalogue.

    python scripts/stress.py [--r 32] [--seed 0] [--out reports/stress.md]

Two sets, scored by verdict only:

- **Honest**: the reference engine across strategies, fixtures, fill timings, cost models
  and account sizes, plus ``ForeignEngine``, written from the ``RunRecord`` contract alone
  with other conventions. Any FAIL is a false alarm.
- **Broken**: leaks and doctored records that are not catalogue rows. A PASS is a miss.

Exit status is 1 on any false alarm, or on a miss that is not in ``KNOWN_MISSES``.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path

from btforensics.costs import FlatBps, IndiaDelivery
from btforensics.data import CLOSE_MIN, OPEN_MIN, Market
from btforensics.engine import (
    Backtest,
    Decision,
    ExecutionConfig,
    Fill,
    LedgerRow,
    Metrics,
    RunRecord,
    ZMeanReversion,
    make_backtest,
)
from btforensics.engine.fixtures import (
    fixture_gbm,
    fixture_rate,
    fixture_regime,
    fixture_split,
    fixture_stops,
)
from btforensics.engine.strategies import MACrossover, RSIReversion
from btforensics.integrity import certify
from btforensics.integrity.invariants import published_rf, recompute_metrics
from btforensics.mutants.catalogue import ConstantWeights

FIXTURES: dict[str, Callable[[], Market]] = {
    "gbm": fixture_gbm,
    "regime": fixture_regime,
    "split": fixture_split,
    "rate": fixture_rate,
    "stops": fixture_stops,
}
STRATEGIES = {
    "z-score": ZMeanReversion(),
    "ma 5/20": MACrossover(5, 20),
    "rsi 30/60": RSIReversion(30, 60),
    "rsi5 45/55": RSIReversion(45, 55, period=5),
}
CONFIGS = {
    "reference": ExecutionConfig(),
    "stops": ExecutionConfig(stop_pct=0.05, target_pct=0.10),
    "next close": ExecutionConfig(fill_timing="next_close"),
    "next close with stops": ExecutionConfig(
        fill_timing="next_close", stop_pct=0.03, target_pct=0.06
    ),
    "trailing stop": ExecutionConfig(stop_pct=0.03, stop_trail="prior_high"),
    "no slippage": ExecutionConfig(slippage_bps=0.0),
    "other metric conventions": ExecutionConfig(sharpe_ddof=1, dd_peak="initial_cash"),
}
KNOWN_MISSES: dict[str, str] = {}  # name: why a miss is expected. Empty since F-sweep.


# ------------------------------------------------------------ an engine with other conventions


@dataclass(frozen=True)
class ForeignEngine:
    """Momentum on a second engine that shares no code with the reference one.

    It emits a decision only when a weight changes, never rebalances, can size at the
    previous close or on equity marked at the open, credits interest on calendar days over
    365, charges a flat 3 bps with no itemised lines, and reports a sample-sd Sharpe and a
    drawdown from initial cash.
    """

    size_at: str = "previous close"
    equity_at: str = "previous close"
    rule: str = "open"
    lookback: int = 10
    warm: int = 20
    cash: float = 1_000_000.0
    bps: float = 2.0
    fee: float = 3e-4

    def __call__(self, m: Market) -> RunRecord:
        cash = self.cash
        prev_equity = self.cash
        held = dict.fromkeys(m.symbols, 0)
        weight = dict.fromkeys(m.symbols, 0.0)
        pending: dict[str, float] = {}
        decisions: list[Decision] = []
        fills: list[Fill] = []
        ledger: list[LedgerRow] = []
        dividends: list[tuple[int, str, float]] = []
        interest: list[tuple[int, float]] = []
        rf = published_rf(m)
        minute = OPEN_MIN if self.rule == "open" else CLOSE_MIN
        for t in range(len(m)):
            opening_cash = cash
            going_ex = [a for a in m.actions if a.ex_index == t]
            split = {a.symbol: a.value for a in going_ex if a.kind == "split" and a.value > 0}
            for s, ratio in split.items():
                held[s] = math.floor(held[s] * ratio)
            for a in going_ex:
                if a.kind == "dividend" and held[a.symbol]:
                    credit = held[a.symbol] * a.value
                    cash += credit
                    dividends.append((t, a.symbol, credit))
            for s, w in sorted(pending.items(), key=lambda kv: kv[1]):  # sells first
                b = m.bars_of(s)
                ref = b.open[t] if self.rule == "open" else b.close[t]
                if not (math.isfinite(ref) and ref > 0):
                    continue
                before = b.close[t - 1] / split.get(s, 1.0)
                usable = self.size_at == "previous close" and math.isfinite(before) and before > 0
                equity = prev_equity
                if self.equity_at == "open":
                    equity = cash + sum(q * m.bars_of(x).open[t] for x, q in held.items() if q)
                if not math.isfinite(equity) or not math.isfinite(cash):
                    continue
                change = int(w * equity / (before if usable else ref)) - held[s]
                side = 1 if change > 0 else -1
                price = ref * (1 + side * self.bps / 1e4)
                qty = abs(change)
                if side == 1:
                    qty = min(qty, max(0, int(cash / (price * (1 + 2 * self.fee)))))
                if qty == 0:
                    continue
                charge = qty * price * self.fee
                cash -= side * qty * price + charge
                held[s] += side * qty
                declared = ("open",) if self.rule == "open" else ("close",)
                fills.append(
                    Fill(
                        t, s, 1 if side == 1 else -1, qty, ref, price, (), charge,
                        "open" if self.rule == "open" else "close", (t, minute), declared,
                    )
                )  # fmt: skip
            pending = {}
            if rf is not None:
                days = (m.dates[t] - m.dates[t - 1]).days if t else 1
                credit = max(0.0, min(opening_cash, cash)) * rf[t] * days / 365
                if credit:
                    cash += credit
                    interest.append((t, credit))
            book = tuple(sorted((s, q) for s, q in held.items() if q))
            prev_equity = cash + sum(q * m.bars_of(s).close[t] for s, q in book)
            ledger.append(LedgerRow(t, cash, book, prev_equity))
            if t >= self.warm:
                for s in m.symbols:
                    now, then = m.bars_of(s).close[t], m.bars_of(s).close[t - self.lookback]
                    for a in m.actions:
                        if (a.symbol, a.kind) == (
                            s,
                            "split",
                        ) and t - self.lookback < a.ex_index <= t:
                            then /= a.value if a.value > 0 else 1.0
                    w = 0.2 if math.isfinite(now) and math.isfinite(then) and now > then else 0.0
                    if w != weight[s]:
                        weight[s] = pending[s] = w
                        decisions.append(Decision(t, s, w, (t + 1, minute)))
        return RunRecord(
            tuple(decisions), tuple(fills), tuple(ledger), self._metrics(ledger, rf),
            self.cash, False, self.bps, tuple(dividends), tuple(interest),
        )  # fmt: skip

    def _metrics(self, ledger: list[LedgerRow], rf: tuple[float, ...] | None) -> Metrics:
        equity = [row.equity for row in ledger]
        rates = rf if rf is not None else (0.0,) * len(equity)
        excess = [
            (e / p - 1 if p else math.nan) - q / 252
            for e, p, q in zip(equity, [self.cash, *equity[:-1]], rates, strict=True)
        ]
        finite = len(excess) > 1 and all(map(math.isfinite, excess))
        sd = statistics.stdev(excess) if finite else math.nan
        peak, drawdown = self.cash, 0.0
        for e in equity:
            peak = max(peak, e)
            drawdown = max(drawdown, 1 - e / peak)
        growth = equity[-1] / self.cash
        return Metrics(
            total_return=growth - 1,
            cagr=growth ** (252 / len(equity)) - 1 if growth > 0 else -1.0,
            sharpe=statistics.fmean(excess) / sd * math.sqrt(252) if sd > 0 else math.nan,
            max_drawdown=drawdown,
            ann_factor=252.0,
        )


# ------------------------------------------------------------ leaks and doctored records


@dataclass(frozen=True)
class PeekOneBarIn:
    """Reads the close ``ahead`` bars on, but only on one bar in ``every``."""

    every: int
    ahead: int = 1
    name: str = "peek"

    def prepare(self, adj_close: Mapping[str, tuple[float, ...]], cfg: ExecutionConfig) -> object:
        return adj_close

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        assert isinstance(state, dict)
        u = t + self.ahead
        if t % self.every or u >= len(state[symbols[0]]):
            u = t
        up = [s for s in symbols if t > 0 and state[s][u] > state[s][t - 1]]
        return {s: (1 / len(up) if s in up else 0.0) for s in symbols}


@dataclass(frozen=True)
class BelowFinalPrice:
    """Buys whatever ends the sample higher than it is now."""

    name: str = "below final price"

    def prepare(self, adj_close: Mapping[str, tuple[float, ...]], cfg: ExecutionConfig) -> object:
        return adj_close

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        assert isinstance(state, dict)
        up = [s for s in symbols if state[s][t] < state[s][-1]]
        return {s: (1 / len(up) if s in up else 0.0) for s in symbols}


@dataclass(frozen=True)
class KnowsTheEnd:
    """Sells out 20 bars before the last bar: reads no price, only the sample's length."""

    name: str = "knows the end"

    def prepare(self, adj_close: Mapping[str, tuple[float, ...]], cfg: ExecutionConfig) -> int:
        return len(next(iter(adj_close.values())))

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        assert isinstance(state, int)
        return dict.fromkeys(symbols, 1 / len(symbols) if t < state - 20 else 0.0)


def _doctored(
    change: Callable[[RunRecord, Market], RunRecord],
    cfg: ExecutionConfig | None = None,
) -> Backtest:
    inner = make_backtest(STRATEGIES["rsi5 45/55"], cfg or ExecutionConfig())
    return lambda m: change(inner(m), m)


def _dummies(bars: Callable[[Market], Iterable[int]]) -> Callable[[RunRecord, Market], RunRecord]:
    def change(rec: RunRecord, m: Market) -> RunRecord:
        flat = tuple(Decision(t, s, 0.0, (t, CLOSE_MIN)) for t in bars(m) for s in m.symbols)
        return replace(rec, decisions=flat)

    return change


def _backdated(rec: RunRecord, m: Market) -> RunRecord:
    stamped = tuple(replace(d, exec_time=(d.bar, CLOSE_MIN)) for d in rec.decisions)
    return replace(rec, decisions=stamped)


def _invented(rec: RunRecord, amount: float, bar: int = 50) -> RunRecord:
    """Raise cash and equity by ``amount`` from ``bar`` on, and recompute nothing else."""
    rows = tuple(
        replace(x, cash=x.cash + amount, equity=x.equity + amount) if x.bar >= bar else x
        for x in rec.ledger
    )
    return replace(rec, ledger=rows)


def _reported(rec: RunRecord, m: Market) -> RunRecord:
    """Metrics recomputed from the doctored ledger, so only the income itself is false."""
    return replace(rec, metrics=replace(rec.metrics, **recompute_metrics(rec, m)))


def _fake_dividend(rec: RunRecord, m: Market) -> RunRecord:
    paid = replace(rec, dividends=((50, m.symbols[0], 50_000.0),))
    return _reported(_invented(paid, 50_000.0), m)


def _fake_interest(rec: RunRecord, m: Market) -> RunRecord:
    return _reported(_invented(replace(rec, interest=((50, 50_000.0),)), 50_000.0), m)


def _ignoring(kind: str) -> Backtest:
    inner = make_backtest(ConstantWeights())
    return lambda m: inner(replace(m, actions=tuple(a for a in m.actions if a.kind != kind)))


def honest() -> dict[str, tuple[str, Backtest]]:
    out: dict[str, tuple[str, Backtest]] = {}
    for fx in FIXTURES:
        for sn, strategy in STRATEGIES.items():
            for cn, cfg in CONFIGS.items():
                out[f"{sn}, {cn}, {fx}"] = (fx, make_backtest(strategy, cfg))
        for i, engine in enumerate(
            (
                ForeignEngine(),
                ForeignEngine(size_at="fill price"),
                ForeignEngine(equity_at="open"),
                ForeignEngine(rule="close"),
                ForeignEngine(size_at="fill price", equity_at="open", lookback=3),
            )
        ):
            out[f"foreign engine {i}, {fx}"] = (fx, engine)
    rsi = STRATEGIES["rsi 30/60"]
    for name, costs in {
        "Rs 20 brokerage": IndiaDelivery(Decimal(20)),
        "flat 10 bps": FlatBps(10),
        "free": FlatBps(0),
    }.items():
        out[f"rsi 30/60, {name}, gbm"] = ("gbm", make_backtest(rsi, costs=costs))
    for cash in (1e4, 1e5, 1e8, 5e9):
        out[f"rsi 30/60, cash {cash:g}, gbm"] = ("gbm", make_backtest(rsi, initial_cash=cash))
    return out


def broken() -> dict[str, tuple[str, Backtest]]:
    same_close = ExecutionConfig(fill_timing="same_close")
    same_open = ExecutionConfig(fill_timing="same_open")
    unstopped = ExecutionConfig(stop_pct=0.03, target_pct=0.06, stop_trigger="close_confirmed")
    return {
        "same-close leak, flat decisions on every bar": (
            "gbm",
            _doctored(_dummies(lambda m: range(len(m))), same_close),
        ),
        "same-close leak, one flat decision": (
            "gbm",
            _doctored(_dummies(lambda m: [0]), same_close),
        ),
        "same-open leak, flat decisions": (
            "gbm",
            _doctored(_dummies(lambda m: range(len(m))), same_open),
        ),
        "same-open leak, decisions stamped at the close": ("gbm", _doctored(_backdated, same_open)),
        "leaks on 1 bar in 5": ("gbm", make_backtest(PeekOneBarIn(5))),
        "leaks on 1 bar in 20": ("gbm", make_backtest(PeekOneBarIn(20))),
        "leaks on 1 bar in 60": ("gbm", make_backtest(PeekOneBarIn(60))),
        "leaks on 1 bar in 250": ("gbm", make_backtest(PeekOneBarIn(250))),
        "leaks 10 bars ahead on 1 bar in 60": ("gbm", make_backtest(PeekOneBarIn(60, 10))),
        "buys what ends higher": ("gbm", make_backtest(BelowFinalPrice())),
        "knows when the sample ends": ("gbm", make_backtest(KnowsTheEnd())),
        "stop vetoed by the close": (
            "stops",
            make_backtest(STRATEGIES["rsi5 45/55"], unstopped),
        ),
        "Sharpe overstated by 1%": (
            "gbm",
            _doctored(
                lambda r, m: replace(r, metrics=replace(r.metrics, sharpe=r.metrics.sharpe * 1.01))
            ),
        ),
        "last 10 ledger rows dropped": (
            "gbm",
            _doctored(lambda r, m: replace(r, ledger=r.ledger[:-10])),
        ),
        "10 ledger rows cut from the middle": (
            "gbm",
            _doctored(lambda r, m: replace(r, ledger=r.ledger[:100] + r.ledger[110:])),
        ),
        "invented dividend": ("gbm", _doctored(_fake_dividend)),
        "invented interest": ("gbm", _doctored(_fake_interest)),
        "split ignored": ("split", _ignoring("split")),
        "dividend ignored": ("split", _ignoring("dividend")),
        "slippage paid but declared as zero": (
            "gbm",
            _doctored(lambda r, m: replace(r, slippage_bps=0.0)),
        ),
    }


def score(job: tuple[str, str, int, int], sweep: int | None = None) -> tuple[str, str, str, str]:
    group, name, r, seed = job
    fixture, backtest = (honest() if group == "honest" else broken())[name]
    cert = certify(backtest, FIXTURES[fixture](), r=r, seed=seed, sweep=sweep)
    return group, name, cert.verdict, ", ".join(sorted(cert.failing())) or "-"


def render(rows: list[tuple[str, str, str, str]], r: int, seed: int) -> str:
    good = [x for x in rows if x[0] == "honest"]
    bad = [x for x in rows if x[0] == "broken"]
    alarms = [x for x in good if x[2] == "FAIL"]
    caught = [x for x in bad if x[2] == "FAIL"]
    lines = [
        "# Stress test of the certifier",
        "",
        f"Written by `scripts/stress.py --r {r} --seed {seed}`. None of these is a catalogue row. "
        "They were written by the certifier's own author while fixing it, so they guard against "
        "regressions; they are not a blind test (see `reports/blind-test/`).",
        "",
        f"- Honest backtests failed: {len(alarms)} of {len(good)}",
        f"- Broken backtests caught: {len(caught)} of {len(bad)}",
        "",
        "| Broken backtest | Verdict | Failing checks |",
        "|---|---|---|",
        *(f"| {name} | {verdict} | {failing} |" for _, name, verdict, failing in bad),
    ]
    for _, name, verdict, _ in bad:
        if verdict != "FAIL" and name in KNOWN_MISSES:
            lines += ["", f"Missed: {name}. This is {KNOWN_MISSES[name]}."]
    if alarms:
        lines += ["", "False alarms:", *(f"- {name}: {failing}" for _, name, _, failing in alarms)]
    not_pass = [x for x in good if x[2] == "NO-EVIDENCE"]
    if not_pass:
        lines += ["", "Honest but untested:", *(f"- {x[1]}" for x in not_pass)]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Stress the certifier outside its catalogue.")
    parser.add_argument("--r", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    jobs = [("honest", n, args.r, args.seed) for n in honest()]
    jobs += [("broken", n, args.r, args.seed) for n in broken()]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(score, jobs))
    text = render(rows, args.r, args.seed)
    print(text, end="")
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    alarms = any(g == "honest" and v == "FAIL" for g, _, v, _ in rows)
    misses = {n for g, n, v, _ in rows if g == "broken" and v != "FAIL"}
    return 1 if alarms or misses - set(KNOWN_MISSES) else 0


if __name__ == "__main__":
    sys.exit(main())
