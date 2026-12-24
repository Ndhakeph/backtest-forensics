"""Ledger and metric invariants, checked on the baseline record alone.

Each check rebuilds something the record reports from the record's own flows (and the
market's raw bars), then compares. Tolerance: |a - b| <= 1e-6 + 1e-9 * max(|a|, |b|).

- L1-cash: cash at every row equals initial cash plus fills, dividends and interest.
- L2-fees: itemised fee lines sum to the fee charged and, when a cost schedule is given, no
  fill pays less than that schedule.
- L3-solvency: cash never goes below zero, at the close or after the fills of any instant
  inside the day, unless the record allows leverage.
- L4-range: every fill price lies inside its raw bar, widened by the slippage; an open or
  close fill is referenced to that bar's own open or close; a stop never fills at a better
  price than the bar's open, nor a target at a worse one; and no fill is larger than the
  bar's whole volume.
- L5-position: positions equal the cumulative signed fill quantity, splits applied.
- L6-adverse: every fill pays at least the slippage the record declares.
- L7-income: dividends credited equal shares held times the declared amount, and interest
  never exceeds cash times the published rate.
- L-equity: the ledger has one row per bar from the first activity to the last bar, and
  equity at every row equals cash plus positions marked at close[bar].
- M-recompute: reported metrics match a recomputation from ledger equity with the true
  annualisation factor and the published risk-free rate (accepting ddof 0 or 1 for Sharpe
  and equity[0] or initial_cash as the starting drawdown peak, which are conventions, not
  defects; a compounded Sharpe or a calendar-day CAGR is accepted when the record declares
  it).
- D-declared: every fill declares the execution instant and inputs that the certifier's
  own ``FILL_RULES`` table gives its rule, and every fill except a stop or target that
  closes the whole position moves the position toward the latest weight decided for that
  symbol, never past it. Without that link a
  leaking backtest could report harmless decisions next to the fills it really made.

An invariant with nothing to check is NO-EVIDENCE, except L2-fees and L7-income, which are
N/A when the record gives them nothing to compare.
"""

from __future__ import annotations

import math
import statistics
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from itertools import accumulate, pairwise
from typing import Literal

from btforensics.costs import CostModel
from btforensics.data import CLOSE_MIN, Market
from btforensics.engine.record import METRIC_CONVENTIONS, METRIC_KEYS, Decision, Fill, RunRecord
from btforensics.integrity.probes import FILL_RULES, ProbeResult, probe_result

INVARIANTS = (
    "L1-cash",
    "L2-fees",
    "L3-solvency",
    "L4-range",
    "L5-position",
    "L6-adverse",
    "L7-income",
    "L-equity",
    "M-recompute",
    "D-declared",
)
ABS_TOL, REL_TOL = 1e-6, 1e-9
PRICE_EPS = 1e-9
SOLVENCY_EPS = 1e-9
PRICE_REL = 1e-9
FEE_ABS, FEE_REL = 1.0, 0.01  # rupees and share by which a fee may sit under the schedule
TARGET_ABS, TARGET_REL = 1.0, 0.01  # shares and share by which a fill may pass its target
DAY_COUNT = 360.0  # the most generous simple-interest convention, for the L7-income ceiling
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


def _fees(rec: RunRecord, market: Market, costs: CostModel | None) -> ProbeResult:
    """Fee lines add up; against ``costs``, no fill pays less than the schedule asks.

    Paying more than the schedule is fine (a broker may charge more), so this is one-sided.
    Without a schedule the check covers arithmetic only and says so.
    """
    detail = ""
    bad: list[int] = []
    checked = 0
    for f in rec.fills:
        problem = ""
        if f.fees:
            lines = float(sum((x.amount for x in f.fees), start=Decimal(0)))
            if not _close(lines, f.fee_total):
                problem = f"lines sum to {lines!r}, charged {f.fee_total!r}"
        if not f.fee_total >= 0:
            problem = f"fee {f.fee_total!r} is negative or not a number"
        if costs is not None and not problem and 0 <= f.bar < len(market):
            side: Literal["buy", "sell"] = "buy" if f.side == 1 else "sell"
            due = costs.fees(market.dates[f.bar], side, f.qty * f.price)
            want = float(sum((x.amount for x in due), start=Decimal(0)))
            if f.fee_total < want * (1.0 - FEE_REL) - FEE_ABS:
                problem = f"charged {f.fee_total:.2f}, the schedule asks {want:.2f}"
        if f.fees or costs is not None or problem:
            checked += 1
        if problem:
            if not bad:
                detail = f"{f.symbol} bar {f.bar}: {problem}"
            bad.append(f.bar)
    if not checked:
        why = "no itemised fees and no cost schedule given: fees not verified"
        return probe_result("L2-fees", 0, 0, 0, 0, None, why, True)
    if costs is None and not bad:
        detail = "arithmetic only, no cost schedule given: fee levels not verified"
    return _summary("L2-fees", checked, bad, detail)


def _solvency(rec: RunRecord) -> ProbeResult:
    """Cash at every close, and after the fills of every instant inside the day.

    Fills at one instant are netted, so a sale at the open may fund a purchase at the same
    open. Each day is replayed from the previous row's cash plus its own dividends; after
    its last fills the row's own cash is used, since L1-cash already checks that sum.
    """
    if rec.leverage_allowed:
        return probe_result("L3-solvency", 0, 0, 0, 0, None, "leverage allowed", True)
    flows: defaultdict[int, defaultdict[int, float]] = defaultdict(lambda: defaultdict(float))
    for f in rec.fills:
        minute = FILL_RULES[f.rule][0] if f.rule in FILL_RULES else f.exec_time[1]
        flows[f.bar][minute] -= f.side * f.qty * f.price + f.fee_total
    for bar, _, amount in rec.dividends:
        flows[bar][-1] += amount
    bad: list[int] = []
    worst, before = math.inf, rec.initial_cash
    for row in sorted(rec.ledger, key=lambda r: r.bar):
        lowest = row.cash
        cash = before
        eps = SOLVENCY_EPS + REL_TOL * abs(before)  # a replayed sum carries rounding
        for minute in sorted(flows.get(row.bar, ()))[:-1]:
            cash += flows[row.bar][minute]
            lowest = min(lowest, cash) if cash < -eps else lowest
        if not lowest >= -SOLVENCY_EPS:
            bad.append(row.bar)
        worst = min(worst, lowest)
        before = row.cash
    worst = worst if rec.ledger else 0.0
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
            problem = "" if lo <= f.price <= hi else f"at {f.price!r} outside [{lo!r}, {hi!r}]"
            if not problem and f.rule in ("open", "close"):
                printed = bars.open[f.bar] if f.rule == "open" else bars.close[f.bar]
                if not math.isclose(f.ref_price, printed, rel_tol=PRICE_REL):
                    problem = f"referenced to {f.ref_price!r}, the {f.rule} printed {printed!r}"
            if not problem and f.rule in ("stop", "target"):
                # The level is set before the bar, so the exit is at the open when the open
                # is already through it, and otherwise on the far side of the open.
                opened = bars.open[f.bar]
                worse = f.side * (f.ref_price - opened)  # than the open, for this side
                if (worse if f.rule == "target" else -worse) > PRICE_EPS + PRICE_REL * abs(opened):
                    than = "worse" if f.rule == "target" else "better"
                    problem = f"fills at {f.ref_price!r}, {than} than the open {opened!r}"
            # Zero volume usually means the feed has none (an index), so it is not compared.
            if not problem and 0 < bars.volume[f.bar] < f.qty:
                problem = f"trades {f.qty} shares, the whole bar traded {bars.volume[f.bar]:.0f}"
        else:
            problem = "is outside the market"
        if problem:
            if not bad:
                detail = f"{f.symbol} bar {f.bar} {f.rule} {problem}"
            bad.append(f.bar)
    return _summary("L4-range", len(rec.fills), bad, detail)


def _splits(market: Market) -> defaultdict[int, list[tuple[str, float]]]:
    splits: defaultdict[int, list[tuple[str, float]]] = defaultdict(list)
    for a in market.actions:
        if a.kind == "split":
            splits[a.ex_index].append((a.symbol, a.value))
    return splits


def _split(qty: int, ratio: float) -> int:
    """Shares after a split, fractions dropped; a ratio that makes no sense changes nothing."""
    if qty and ratio > 0 and math.isfinite(qty * ratio):
        return math.floor(qty * ratio)
    return qty


def _opening_books(rec: RunRecord, market: Market) -> dict[int, dict[str, int]]:
    """Positions each ledger bar opens with: the previous row's, after splits going ex."""
    splits = _splits(market)
    out: dict[int, dict[str, int]] = {}
    held: dict[str, int] = {}
    for row in sorted(rec.ledger, key=lambda r: r.bar):
        for sym, ratio in splits.get(row.bar, ()):
            if sym in held:
                held[sym] = _split(held[sym], ratio)
        out[row.bar] = held
        held = dict(row.positions)
    return out


def _position(rec: RunRecord, market: Market) -> ProbeResult:
    splits = _splits(market)
    fills: defaultdict[int, list[tuple[str, int]]] = defaultdict(list)
    for f in rec.fills:
        fills[f.bar].append((f.symbol, f.side * f.qty))
    held: dict[str, int] = {}
    done, detail = -1, ""
    bad: list[int] = []
    for row in sorted(rec.ledger, key=lambda r: r.bar):
        for bar in range(done + 1, row.bar + 1):
            for sym, ratio in splits.get(bar, ()):
                if sym in held:
                    held[sym] = _split(held[sym], ratio)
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
    slip = rec.slippage_bps / 1e4
    for f in rec.fills:
        owed = f.ref_price * (1.0 + f.side * slip)
        eps = PRICE_EPS + PRICE_REL * abs(owed)
        if not f.side * (f.price - owed) >= -eps:
            if not bad:
                side = "buy" if f.side == 1 else "sell"
                detail = (
                    f"{f.symbol} bar {f.bar} {side} at {f.price!r}; ref {f.ref_price!r} with "
                    f"the declared {rec.slippage_bps:g} bps is {owed!r}"
                )
            bad.append(f.bar)
    return _summary("L6-adverse", len(rec.fills), bad, detail)


def _income(rec: RunRecord, market: Market) -> ProbeResult:
    """Dividends against the market's own actions, interest against the published rate.

    The cash identity alone cannot see invented income: it replays whatever the record says
    was credited. A dividend belongs to the shares held into the ex-date (splits first).
    Interest has several day-count conventions, so only a ceiling is checked.
    """
    opening = _opening_books(rec, market)
    due: defaultdict[tuple[int, str], float] = defaultdict(float)
    for a in market.actions:
        if a.kind == "dividend":
            held = opening.get(a.ex_index, {}).get(a.symbol, 0)
            if held:
                due[(a.ex_index, a.symbol)] += held * a.value
    paid: defaultdict[tuple[int, str], float] = defaultdict(float)
    for bar, sym, amount in rec.dividends:
        paid[(bar, sym)] += amount
    detail = ""
    bad: list[int] = []
    keys = sorted({*due, *paid})
    for key in keys:
        if not _close(paid[key], due[key]):
            if not bad:
                detail = (
                    f"{key[1]} bar {key[0]}: dividend credited {paid[key]!r}, "
                    f"shares held into the ex-date earn {due[key]!r}"
                )
            bad.append(key[0])
    rf = published_rf(market)
    ann = true_ann_factor(market.dates)
    credited: defaultdict[int, float] = defaultdict(float)
    for bar, amount in rec.interest:
        credited[bar] += amount
    # The day's own interest is taken out first, or a large credit would raise its ceiling.
    cash = {row.bar: row.cash - credited.get(row.bar, 0.0) for row in rec.ledger}
    closing = {row.bar: row.cash for row in rec.ledger}
    for bar, amount in sorted(credited.items()):
        ceiling = 0.0
        if rf is not None and 0 <= bar < len(market):
            days = (market.dates[bar] - market.dates[bar - 1]).days if bar else 1
            base = max(0.0, cash.get(bar, 0.0), closing.get(bar - 1, rec.initial_cash))
            rate = max(0.0, rf[bar], rf[bar - 1] if bar else 0.0)
            ceiling = base * rate * max(1.0 / ann, days / DAY_COUNT)
        if amount > ceiling and not _close(amount, ceiling):
            if not bad:
                detail = (
                    f"bar {bar}: interest {amount!r}, the published rate allows {ceiling!r}"
                    if rf is not None
                    else f"bar {bar}: interest {amount!r} with no published rate"
                )
            bad.append(bar)
    checked = len(keys) + len(credited)
    if not checked:
        why = "no dividend fell due and no interest was credited"
        return probe_result("L7-income", 0, 0, 0, 0, None, why, True)
    return _summary("L7-income", checked, bad, detail)


def _missing_row(rec: RunRecord, market: Market) -> tuple[int, str] | None:
    """The first bar at which the ledger is not one row per bar, or None.

    A gap hides whatever happened inside it: drawdowns, fills, and, because metrics count
    rows, years. A ledger may start late (after a warm-up), but not after the first fill or
    more than one bar after the first decision, and it must run to the last bar.
    """
    bars = sorted(row.bar for row in rec.ledger)
    if not bars:
        return None
    for a, b in pairwise(bars):
        if b != a + 1:
            what = "twice" if a == b else "missing"
            return min(a + 1, b), f"the row for bar {min(a + 1, b)} is {what}"
    active = min([*(f.bar for f in rec.fills), *(d.bar + 1 for d in rec.decisions)], default=None)
    if active is not None and bars[0] > active:
        return active, f"the ledger starts at bar {bars[0]}, activity at bar {active}"
    if bars[-1] != len(market) - 1:
        return bars[-1], f"the ledger ends at bar {bars[-1]}, the market at bar {len(market) - 1}"
    return None


def _equity(rec: RunRecord, market: Market) -> ProbeResult:
    detail = ""
    bad: list[int] = []
    gap = _missing_row(rec, market)
    if gap is not None:
        bad, detail = [gap[0]], gap[1]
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
    return _summary("L-equity", len(rec.ledger) + (gap is not None), bad, detail)


def _targets(
    f: Fill, weight: float, opening_equity: float, closing_equity: float, prev_close: float
) -> tuple[float, float]:
    """The lowest and highest share count a weight can mean under common sizing conventions.

    Engines size on the previous or the current equity and at the fill's reference price or
    the previous close, so every combination is allowed.
    """
    counts = [
        weight * equity / price
        for equity in (opening_equity, closing_equity)
        for price in (f.ref_price, prev_close)
        if math.isfinite(equity) and math.isfinite(price) and price > 0
    ]
    return (min(counts), max(counts)) if counts else (math.nan, math.nan)


def _off_target(f: Fill, before: int, low: float, high: float) -> bool:
    """True when the fill moves away from its target or past it, beyond the tolerance."""
    after = before + f.side * f.qty
    if f.side == 1:
        return not after <= high + TARGET_ABS + TARGET_REL * abs(high)
    return not after >= low - TARGET_ABS - TARGET_REL * abs(low)


def _declared(rec: RunRecord, market: Market) -> ProbeResult:
    detail = ""
    bad: list[int] = []
    opening = _opening_books(rec, market)
    ratio: defaultdict[tuple[int, str], float] = defaultdict(lambda: 1.0)
    for bar, pairs in _splits(market).items():
        for sym, r in pairs:
            ratio[(bar, sym)] *= r if r > 0 else 1.0
    equity = {row.bar: row.equity for row in rec.ledger}
    by_symbol: defaultdict[str, list[Decision]] = defaultdict(list)
    for d in sorted(rec.decisions, key=lambda d: d.exec_time):  # stable: later entries win ties
        by_symbol[d.symbol].append(d)
    stamps = {sym: [d.exec_time for d in ds] for sym, ds in by_symbol.items()}
    traded: defaultdict[tuple[int, str], int] = defaultdict(int)
    for f in rec.fills:
        problem = ""
        entry = FILL_RULES.get(f.rule)
        before = opening.get(f.bar, {}).get(f.symbol, 0) + traded[(f.bar, f.symbol)]
        traded[(f.bar, f.symbol)] += f.side * f.qty
        if entry is None or (f.exec_time, frozenset(f.inputs)) != ((f.bar, entry[0]), entry[1]):
            allowed = "no such rule" if entry is None else f"{entry[0]} reading {sorted(entry[1])}"
            problem = (
                f"declares {f.exec_time} reading {sorted(f.inputs)}; the table allows {allowed}"
            )
        elif f.bar not in equity:
            problem = "is on a bar with no ledger row"
        elif f.rule in ("stop", "target") and before and before + f.side * f.qty == 0:
            pass  # a full exit at a level needs no decision; what triggers it is the bar
        else:
            # Any other stop or target opens or trims a position, so like an open or close
            # fill it needs a decision behind it. Otherwise the intrabar exemption would
            # cover any trade relabelled as a stop.
            n = bisect_right(stamps.get(f.symbol, []), f.exec_time)
            if n == 0:
                problem = (
                    f"at {f.exec_time} has no decision for {f.symbol} at or before {f.exec_time}"
                )
            elif f.symbol in market.symbols and 0 <= f.bar < len(market):
                d = by_symbol[f.symbol][n - 1]
                prev = market.bars_of(f.symbol).close[f.bar - 1] if f.bar else math.nan
                low, high = _targets(
                    f,
                    d.weight,
                    equity.get(f.bar - 1, rec.initial_cash),
                    equity[f.bar],
                    prev / ratio[(f.bar, f.symbol)],
                )
                if _off_target(f, before, low, high):
                    verb = "buys" if f.side == 1 else "sells"
                    problem = (
                        f"{verb} {f.qty} from {before}, but the decision in force (weight "
                        f"{d.weight:g} at {d.exec_time}) targets {low:.0f} to {high:.0f} shares"
                    )
        if problem:
            if not bad:
                detail = f"{f.symbol} bar {f.bar} {f.rule} {problem}"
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


def _compounded_sharpe(equity: Sequence[float], ann: float, rf: float) -> float | None:
    """Compounded annual return less the rate, over the volatility of compounded returns.

    The definition Backtesting.py reports: g is the geometric mean growth per bar and v the
    sample variance of returns; the annual return is g**ann - 1 and the annual variance
    (v + g**2)**ann - g**(2 ann), the variance of a product of ann independent returns.
    """
    if len(equity) < 3 or not all(math.isfinite(e) and e > 0 for e in equity):
        return None
    r = [b / a - 1.0 for a, b in pairwise(equity)]
    mean = math.fsum(r) / len(r)
    var = math.fsum((x - mean) ** 2 for x in r) / (len(r) - 1)
    g = math.exp(math.fsum(map(math.log1p, r)) / len(r))
    if math.sqrt(var) <= SD_FLOOR:
        return None
    try:
        return float(g**ann - 1.0 - rf) / math.sqrt((var + g * g) ** ann - g ** (2.0 * ann))
    except (OverflowError, ValueError, ZeroDivisionError):
        return None


def _declared_metrics(rec: RunRecord, market: Market) -> dict[str, float | None]:
    """The metrics whose definition the record declares, under that definition."""
    out: dict[str, float | None] = {}
    equity = [row.equity for row in rec.ledger]
    if "sharpe:compounded" in rec.conventions:
        rates = published_rf(market) or (0.0,)
        rf = math.fsum(rates) / len(rates)
        out["sharpe"] = _compounded_sharpe(equity, true_ann_factor(market.dates), rf)
    if "cagr:calendar" in rec.conventions:
        days = (market.dates[rec.ledger[-1].bar] - market.dates[rec.ledger[0].bar]).days
        out["cagr"] = _cagr(equity[-1] / rec.initial_cash, days / 365.25) if days > 0 else None
    return out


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


def accepted_metrics(rec: RunRecord, market: Market) -> dict[str, tuple[float, ...]]:
    """Every value the certifier accepts for each reported metric; the first is its own.

    Sharpe is accepted under population (ddof=0) or sample (ddof=1) standard deviation,
    and max drawdown with the running peak started at equity[0] or at initial_cash. These
    are reporting conventions, not defects. Sharpe is absent when it is undefined.

    A definition named in ``rec.conventions`` replaces the default for its metric instead of
    adding to it, so declaring one never widens what passes.
    """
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
    for key, value in _declared_metrics(rec, market).items():
        if value is None:
            allowed.pop(key, None)
        else:
            allowed[key] = (value,)
    return allowed


def metric_matches(reported: float, accepted: Sequence[float]) -> bool:
    """True when a reported metric equals any accepted value within the tolerance."""
    return any(_close(reported, v) for v in accepted)


def _recompute(rec: RunRecord, market: Market) -> ProbeResult:
    """Compare reported metrics against an independent recomputation from ledger equity.

    Wrong annualisation (M1) and a total-return Sharpe when a rate is present (M2) fail;
    the conventions in ``accepted_metrics`` do not.
    """
    if not rec.ledger:
        return _summary("M-recompute", 0, [], "")
    unknown = sorted(set(rec.conventions) - set(METRIC_CONVENTIONS))
    if unknown:
        why = f"unknown metric convention {unknown[0]!r}; known: {', '.join(METRIC_CONVENTIONS)}"
        return probe_result("M-recompute", 1, 1, 1, 0, None, why)
    allowed = accepted_metrics(rec, market)
    keys = [k for k in METRIC_KEYS if k in allowed]
    wrong = [k for k in keys if not metric_matches(rec.metrics[k], allowed[k])]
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


def check_invariants(
    rec: RunRecord, market: Market, costs: CostModel | None = None
) -> tuple[ProbeResult, ...]:
    """The invariants in ``INVARIANTS`` order; ``costs`` is the schedule L2-fees checks."""
    return (
        _cash(rec),
        _fees(rec, market, costs),
        _solvency(rec),
        _range(rec, market),
        _position(rec, market),
        _adverse(rec),
        _income(rec, market),
        _equity(rec, market),
        _recompute(rec, market),
        _declared(rec, market),
    )
