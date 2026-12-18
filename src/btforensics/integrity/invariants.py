"""Ledger and metric invariants, checked on the baseline record alone.

Each check rebuilds something the record reports from the record's own flows (and the
market's raw bars), then compares. Tolerance: |a - b| <= 1e-6 + 1e-9 * max(|a|, |b|).

- L1-cash: cash at every row equals initial cash plus fills, dividends and interest.
- L3-solvency: cash never goes below zero unless the record allows leverage.
- L4-range: every fill price lies inside its raw bar, widened by the slippage.
- L5-position: positions equal the cumulative signed fill quantity, splits applied.
- L6-adverse: slippage never favours the trader.
- L-equity: equity at every row equals cash plus positions marked at close[bar].
- M-recompute: reported metrics match a recomputation from ledger equity with the true
  annualisation factor and the published risk-free rate (accepting ddof 0 or 1 for Sharpe
  and equity[0] or initial_cash as the starting drawdown peak, which are conventions, not
  defects).
- D-declared: every fill declares the execution instant and inputs that the certifier's
  own ``FILL_RULES`` table gives its rule, and every open or close fill is backed by a
  decision for that symbol at or before the fill's execution time.

An invariant with nothing to check is NO-EVIDENCE.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from itertools import accumulate, pairwise

from btforensics.data import CLOSE_MIN, Instant, Market
from btforensics.engine.record import METRIC_KEYS, RunRecord
from btforensics.integrity.probes import FILL_RULES, ProbeResult, probe_result

INVARIANTS = (
    "L1-cash",
    "L3-solvency",
    "L4-range",
    "L5-position",
    "L6-adverse",
    "L-equity",
    "M-recompute",
    "D-declared",
)
ABS_TOL, REL_TOL = 1e-6, 1e-9
PRICE_EPS = 1e-9
SOLVENCY_EPS = 1e-9
SD_FLOOR = 1e-12  # per-bar sd of excess returns below which Sharpe is rounding noise


def _close(a: float, b: float) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return float(a).hex() == float(b).hex()
    return abs(a - b) <= ABS_TOL + REL_TOL * max(abs(a), abs(b))


def _summary(probe: str, checked: int, bad: Sequence[int], detail: str) -> ProbeResult:
    """Counts are items checked (live) and items breaking (detected); first_bar is the earliest."""
    head = f"{len(bad)} of {checked} break" if checked else "nothing to check"
    return probe_result(
        probe,
        checked,
        checked,
        len(bad),
        0,
        min(bad) if bad else None,
        f"{head}; {detail}" if detail else head,
    )


# ------------------------------------------------------------ ledger invariants


def _cash(rec: RunRecord) -> ProbeResult:
    flows: defaultdict[int, list[float]] = defaultdict(list)
    for bar, _, amount in rec.dividends:
        flows[bar].append(amount)
    for f in rec.fills:
        notional = f.qty * f.price
        flows[f.bar].append(-(notional + f.fee_total) if f.side == 1 else notional - f.fee_total)
    for bar, amount in rec.interest:
        flows[bar].append(amount)
    cash, done, detail = rec.initial_cash, -1, ""
    bad: list[int] = []
    for row in sorted(rec.ledger, key=lambda r: r.bar):
        for bar in sorted(b for b in flows if done < b <= row.bar):
            for amount in flows[bar]:
                cash += amount
        done = row.bar
        if not _close(cash, row.cash):
            if not bad:
                detail = f"bar {row.bar}: ledger {row.cash!r}, flows give {cash!r}"
            bad.append(row.bar)
    return _summary("L1-cash", len(rec.ledger), bad, detail)


def _solvency(rec: RunRecord) -> ProbeResult:
    if rec.leverage_allowed:
        return probe_result("L3-solvency", 0, 0, 0, 0, None, "leverage allowed", True)
    bad = [row.bar for row in rec.ledger if not row.cash >= -SOLVENCY_EPS]
    worst = min((row.cash for row in rec.ledger), default=0.0)
    return _summary("L3-solvency", len(rec.ledger), bad, f"lowest cash {worst!r}")


def _range(rec: RunRecord, market: Market) -> ProbeResult:
    bps = rec.slippage_bps / 1e4
    detail = ""
    bad: list[int] = []
    for f in rec.fills:
        if f.symbol in market.symbols and 0 <= f.bar < len(market):
            bars = market.bars_of(f.symbol)
            lo = bars.low[f.bar] * (1.0 - bps) - PRICE_EPS
            hi = bars.high[f.bar] * (1.0 + bps) + PRICE_EPS
            ok = lo <= f.price <= hi
        else:
            lo = hi = math.nan
            ok = False
        if not ok:
            if not bad:
                detail = f"{f.symbol} bar {f.bar} {f.rule} at {f.price!r} outside [{lo!r}, {hi!r}]"
            bad.append(f.bar)
    return _summary("L4-range", len(rec.fills), bad, detail)


def _position(rec: RunRecord, market: Market) -> ProbeResult:
    splits: defaultdict[int, list[tuple[str, float]]] = defaultdict(list)
    for a in market.actions:
        if a.kind == "split":
            splits[a.ex_index].append((a.symbol, a.value))
    fills: defaultdict[int, list[tuple[str, int]]] = defaultdict(list)
    for f in rec.fills:
        fills[f.bar].append((f.symbol, f.side * f.qty))
    held: dict[str, int] = {}
    done, detail = -1, ""
    bad: list[int] = []
    for row in sorted(rec.ledger, key=lambda r: r.bar):
        for bar in range(done + 1, row.bar + 1):
            for sym, ratio in splits.get(bar, ()):
                if held.get(sym, 0) and ratio > 0 and math.isfinite(held[sym] * ratio):
                    held[sym] = math.floor(held[sym] * ratio)
            for sym, qty in fills.get(bar, ()):
                held[sym] = held.get(sym, 0) + qty
        done = row.bar
        expected = {s: q for s, q in held.items() if q != 0}
        reported = {s: q for s, q in row.positions if q != 0}
        if expected != reported:
            if not bad:
                detail = f"bar {row.bar}: ledger {reported}, fills give {expected}"
            bad.append(row.bar)
    return _summary("L5-position", len(rec.ledger), bad, detail)


def _adverse(rec: RunRecord) -> ProbeResult:
    detail = ""
    bad: list[int] = []
    for f in rec.fills:
        ok = (
            f.price >= f.ref_price - PRICE_EPS
            if f.side == 1
            else f.price <= f.ref_price + PRICE_EPS
        )
        if not ok:
            if not bad:
                side = "buy" if f.side == 1 else "sell"
                detail = f"{f.symbol} bar {f.bar} {side} at {f.price!r} vs ref {f.ref_price!r}"
            bad.append(f.bar)
    return _summary("L6-adverse", len(rec.fills), bad, detail)


def _equity(rec: RunRecord, market: Market) -> ProbeResult:
    detail = ""
    bad: list[int] = []
    for row in sorted(rec.ledger, key=lambda r: r.bar):
        if 0 <= row.bar < len(market) and all(s in market.symbols for s, _ in row.positions):
            holdings = sum(qty * market.bars_of(s).close[row.bar] for s, qty in row.positions)
            expected = row.cash + holdings
            ok = _close(expected, row.equity)
        else:
            expected = math.nan
            ok = False
        if not ok:
            if not bad:
                detail = f"bar {row.bar}: ledger {row.equity!r}, mark gives {expected!r}"
            bad.append(row.bar)
    return _summary("L-equity", len(rec.ledger), bad, detail)


def _declared(rec: RunRecord) -> ProbeResult:
    detail = ""
    bad: list[int] = []
    held_at_close = {row.bar: dict(row.positions) for row in rec.ledger}
    earliest_decision: dict[str, Instant] = {}
    for d in rec.decisions:
        prev = earliest_decision.get(d.symbol)
        if prev is None or d.exec_time < prev:
            earliest_decision[d.symbol] = d.exec_time
    for f in rec.fills:
        entry = FILL_RULES.get(f.rule)
        matches = entry is not None and (f.exec_time, frozenset(f.inputs)) == (
            (f.bar, entry[0]),
            entry[1],
        )
        # A stop or target is a full exit, so the stop's intrabar exemption cannot be
        # claimed by a buy or a partial sell relabelled as one.
        is_exit = f.rule not in ("stop", "target") or (
            f.side == -1 and held_at_close.get(f.bar, {}).get(f.symbol, 0) == 0
        )
        first_dec = earliest_decision.get(f.symbol)
        has_decision = f.rule not in ("open", "close") or (
            first_dec is not None and first_dec <= f.exec_time
        )
        if matches and is_exit and has_decision:
            continue
        if not bad:
            if not matches:
                allowed = (
                    "no such rule" if entry is None else f"{entry[0]} reading {sorted(entry[1])}"
                )
                detail = (
                    f"{f.symbol} bar {f.bar} {f.rule} declares {f.exec_time} reading "
                    f"{sorted(f.inputs)}; the table allows {allowed}"
                )
            elif not is_exit:
                detail = (
                    f"{f.symbol} bar {f.bar} {f.rule} is not a full exit "
                    f"(side {f.side}, position after the bar is not zero)"
                )
            else:
                detail = (
                    f"{f.symbol} bar {f.bar} {f.rule} at {f.exec_time} has no decision "
                    f"for {f.symbol} at or before {f.exec_time}"
                )
        bad.append(f.bar)
    return _summary("D-declared", len(rec.fills), bad, detail)


# ------------------------------------------------------------ metrics


def true_ann_factor(dates: Sequence[date]) -> float:
    """252 for daily bars, 52 for weekly, 12 otherwise, from the median calendar gap."""
    if len(dates) < 2:
        return 252.0
    gap = statistics.median((b - a).days for a, b in pairwise(dates))
    if gap <= 4:
        return 252.0
    return 52.0 if gap <= 8 else 12.0


def published_rf(market: Market) -> tuple[float, ...] | None:
    """Per bar t, the latest "rf" value (index <= t) known by the close of t, else 0."""
    series = next((a for a in market.aux if a.name == "rf"), None)
    if series is None:
        return None
    out: list[float] = []
    for t in range(len(market)):
        now = (t, CLOSE_MIN)
        out.append(
            next((series.values[i] for i in range(t, -1, -1) if series.known_at[i] <= now), 0.0)
        )
    return tuple(out)


def _sharpe(x: Sequence[float], ann: float, *, ddof: int = 0) -> float | None:
    """Annualised mean over sd (population if ddof=0, sample if ddof=1), two passes with
    exact sums. NaN if any x is not finite; None (undefined) when len(x) <= ddof or the
    sd is at most ``SD_FLOOR``, since a Sharpe ratio of rounding noise (an all-cash book
    earning exactly the rate) means nothing."""
    if not all(math.isfinite(xi) for xi in x):
        return math.nan
    n = len(x)
    if n <= ddof:
        return None
    mean = math.fsum(x) / n
    sd = math.sqrt(math.fsum((xi - mean) ** 2 for xi in x) / (n - ddof))
    return mean / sd * math.sqrt(ann) if sd > SD_FLOOR else None


def _max_drawdown(equity: Sequence[float], initial_peak: float | None = None) -> float:
    """Largest 1 - equity / running peak; rows where the ratio is undefined (NaN, or a
    peak <= 0) are skipped, and no fall at all is 0. When ``initial_peak`` is given, the
    running peak starts at ``initial_peak`` instead of ``equity[0]``."""
    if not equity:
        return 0.0
    first = max(initial_peak, equity[0]) if initial_peak is not None else equity[0]
    peaks = accumulate((first, *equity[1:]), max)
    drops = [1.0 - e / p for e, p in zip(equity, peaks, strict=True) if p > 0]
    return max([0.0, *(d for d in drops if not math.isnan(d))])


def _cagr(growth: float, years: float) -> float:
    """exp(log(growth) / years) - 1; a final equity at or below zero is a total loss."""
    if math.isnan(growth):
        return math.nan
    if growth <= 0:
        return -1.0
    try:
        return math.expm1(math.log(growth) / years)
    except OverflowError:
        return math.inf


def _excess_returns(rec: RunRecord, market: Market) -> tuple[float, list[float], list[float]]:
    ann = true_ann_factor(market.dates)
    rf_all = published_rf(market)
    equity = [row.equity for row in rec.ledger]
    before = [rec.initial_cash, *equity[:-1]]
    excess = [
        (e - b) / b - (rf_all[row.bar] if rf_all is not None else 0.0) / ann if b != 0 else math.nan
        for row, e, b in zip(rec.ledger, equity, before, strict=True)
    ]
    return ann, equity, excess


def recompute_metrics(rec: RunRecord, market: Market) -> dict[str, float]:
    """The certifier's own metrics from ledger equity, written apart from the engine's code.

    Definitions: simple returns against the previous equity (the first against initial
    cash); Sharpe on returns in excess of the published rate, population sd, times
    sqrt(ann); drawdown from a running peak that starts at the first row; CAGR through logs
    over n / ann years; ann from the calendar. The engine's metrics are read only to compare.
    Sharpe is left out when it is undefined (see ``_sharpe``).
    """
    ann, equity, excess = _excess_returns(rec, market)
    growth = equity[-1] / rec.initial_cash
    out = {
        "total_return": growth - 1.0,
        "cagr": _cagr(growth, len(equity) / ann),
        "max_drawdown": _max_drawdown(equity),
        "ann_factor": ann,
    }
    sharpe = _sharpe(excess, ann)
    if sharpe is not None:
        out["sharpe"] = sharpe
    return out


def _recompute(rec: RunRecord, market: Market) -> ProbeResult:
    """Compare reported metrics against an independent recomputation from ledger equity.

    Sharpe is accepted under population (ddof=0) or sample (ddof=1) standard deviation,
    and max drawdown is accepted with the running peak started at equity[0] or at
    initial_cash. These are reporting conventions, not defects; wrong annualisation (M1)
    or total-return Sharpe when a rate is present (M2) still fail.
    """
    if not rec.ledger:
        return _summary("M-recompute", 0, [], "")
    ann, equity, excess = _excess_returns(rec, market)
    again = recompute_metrics(rec, market)
    allowed: dict[str, tuple[float, ...]] = {k: (v,) for k, v in again.items()}
    if "sharpe" in again:
        ddof1 = _sharpe(excess, ann, ddof=1)
        if ddof1 is not None and ddof1.hex() != again["sharpe"].hex():
            allowed["sharpe"] = (again["sharpe"], ddof1)
    mdd_cash = _max_drawdown(equity, initial_peak=rec.initial_cash)
    if mdd_cash.hex() != again["max_drawdown"].hex():
        allowed["max_drawdown"] = (again["max_drawdown"], mdd_cash)
    keys = [k for k in METRIC_KEYS if k in allowed]
    wrong = [k for k in keys if not any(_close(rec.metrics[k], v) for v in allowed[k])]
    detail = ", ".join(
        f"{k} reported {rec.metrics[k]!r} vs {' or '.join(repr(v) for v in allowed[k])}"
        for k in wrong
    )
    head = f"{len(wrong)} of {len(keys)} metrics differ"
    if len(keys) < len(METRIC_KEYS):
        head += "; sharpe not compared (excess returns are rounding noise)"
    n = len(keys)
    return probe_result(
        "M-recompute", n, n, len(wrong), 0, None, f"{head}; {detail}" if wrong else head
    )


def check_invariants(rec: RunRecord, market: Market) -> tuple[ProbeResult, ...]:
    """The invariants in ``INVARIANTS`` order."""
    return (
        _cash(rec),
        _solvency(rec),
        _range(rec, market),
        _position(rec, market),
        _adverse(rec),
        _equity(rec, market),
        _recompute(rec, market),
        _declared(rec),
    )
