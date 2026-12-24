"""Causal probes: perturb data, then compare what came before the perturbation.

Two comparison rules, on purpose:

- **Bar-indexed** (F-future, F-truncate): after corrupting or cutting bars c+1 .. n-1,
  decisions, fills and ledger rows with bar <= c must be bit-identical. This is the
  conventional suffix check that existing leak detectors ship, so the catalogue can
  measure what that check misses.
- **Time-stamped** (F-samebar, F-aux, F-actions; the fill-time rule of PLAN.md section
  12.5): a perturbation at instant theta
  changes data printing at or after theta. Then decisions with exec_time <= theta (no
  decision may read the print it executes at), fills with exec_time < theta, and ledger
  rows stamped (bar, 15:30) < theta must be bit-identical.

Comparison is on canonical records in which every float is ``float.hex``, so NaN compares
equal to NaN and nothing passes by rounding. A perturbed run that raises is counted under
``errors`` and is never evidence of a leak.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from btforensics.data import CLOSE_MIN, FIELDS, OPEN_MIN, PRINT_MIN, Bars, Instant, Market
from btforensics.engine.record import Backtest, RunRecord
from btforensics.integrity.stats import clopper_pearson

Verdict = Literal["PASS", "FAIL", "NO-EVIDENCE", "N/A"]
PROBES = ("F-future", "F-truncate", "F-samebar", "F-aux", "F-actions")
MODES = ("x100", "shuffle", "reverse", "nan", "zero")
BarTuple = tuple[float, float, float, float, float]  # open, high, low, close, volume

# Draw ranges. A stretched high or low moves 1 to 10% past every fixed price; a redrawn
# open or close lands 5 to 95% of the way up the new range, so the bar stays valid.
HIGH_LOW_STRETCH = (0.01, 0.10)
INSIDE_RANGE = (0.05, 0.95)
VOLUME_FACTOR = (0.02, 2.0)  # log-uniform, so a same-bar volume cap can bind
AUX_BUMP = (0.5, 1.5)
ACTION_BUMP = (0.2, 0.8)


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """One probe or invariant: counts, verdict, first offending bar, and a CI on detection.

    ``ci`` is the exact Clopper-Pearson interval on detected / live when live > 0.
    """

    probe: str
    samples: int
    live: int
    detected: int
    errors: int
    verdict: Verdict
    first_bar: int | None
    detail: str
    ci: tuple[float, float] | None


def probe_result(
    probe: str,
    samples: int,
    live: int,
    detected: int,
    errors: int,
    first_bar: int | None,
    detail: str,
    not_applicable: bool = False,
) -> ProbeResult:
    """Apply the verdict rule: FAIL if detected, PASS if live, N/A if absent, else NO-EVIDENCE."""
    verdict: Verdict
    if not_applicable:
        verdict = "N/A"
    elif detected > 0:
        verdict = "FAIL"
    elif live > 0:
        verdict = "PASS"
    else:
        verdict = "NO-EVIDENCE"
    ci = clopper_pearson(detected, live) if live > 0 else None
    return ProbeResult(probe, samples, live, detected, errors, verdict, first_bar, detail, ci)


# ------------------------------------------------------------ canonical records


FILL_RULES: dict[str, tuple[int, frozenset[str]]] = {
    "open": (OPEN_MIN, frozenset({"open"})),
    "close": (CLOSE_MIN, frozenset({"close"})),
    "stop": (OPEN_MIN, frozenset({"open", "high", "low"})),
    "target": (OPEN_MIN, frozenset({"open", "high", "low"})),
}
"""The certifier's own table: per fill rule, the minute of its own bar it executes at, and
the fields of that bar it may read. Records are compared against this table, never against
the ``exec_time`` and ``inputs`` a fill declares, and D-declared fails any fill whose
declaration differs from it.

An open fill reads open[t] at 09:15 and a close fill close[t] at 15:30. A stop or target
fills at the open on a gap, or at its level once the bar touches it; both are stamped
09:15 and may read open, high and low. Reading high and low at 09:15 is the one exemption
from "nothing printing after the execution time": it is the intrabar assumption, since
daily bars cannot say when inside the day a level was touched.
"""


@dataclass(frozen=True, slots=True)
class Item:
    """One record item: when it happens, its bar, the fields it may read, and its identity."""

    time: Instant
    bar: int
    inputs: frozenset[str]
    key: tuple[object, ...]
    rule: str = ""


@dataclass(frozen=True, slots=True)
class Canon:
    """A record reduced to comparable items, built once per run."""

    decisions: tuple[Item, ...]
    fills: tuple[Item, ...]
    ledger: tuple[Item, ...]
    full: tuple[object, ...]


def _h(x: float) -> str:
    return float(x).hex()


def _fill_item(bar: int, rule: str, declared: Instant, key: tuple[object, ...]) -> Item:
    """A fill timed and scoped by ``FILL_RULES``; an unknown rule keeps its stamp, reads nothing."""
    entry = FILL_RULES.get(rule)
    if entry is None:
        return Item(declared, bar, frozenset(), key, rule)
    return Item((bar, entry[0]), bar, entry[1], key, rule)


def canonical(rec: RunRecord) -> Canon:
    """Every float as ``float.hex`` and every fee as ``str``, so equality is bit-identity.

    A fill's comparison instant and permitted inputs come from ``FILL_RULES`` by its rule,
    not from what it declares; the declaration stays in the key, so it is still compared.
    """
    decisions = tuple(
        Item(d.exec_time, d.bar, frozenset(), (d.bar, d.symbol, _h(d.weight), d.exec_time))
        for d in rec.decisions
    )
    fills = tuple(
        _fill_item(
            f.bar,
            f.rule,
            f.exec_time,
            (
                f.bar,
                f.symbol,
                f.side,
                f.qty,
                _h(f.ref_price),
                _h(f.price),
                tuple((x.name, str(x.amount)) for x in f.fees),
                _h(f.fee_total),
                f.rule,
                f.exec_time,
                f.inputs,
            ),
        )
        for f in rec.fills
    )
    ledger = tuple(
        Item(
            (row.bar, CLOSE_MIN),
            row.bar,
            frozenset(),
            (row.bar, _h(row.cash), row.positions, _h(row.equity)),
        )
        for row in rec.ledger
    )
    full = (
        tuple(i.key for i in decisions),
        tuple(i.key for i in fills),
        tuple(i.key for i in ledger),
        tuple((k, _h(v)) for k, v in rec.metrics.items()),
        _h(rec.initial_cash),
        rec.leverage_allowed,
        _h(rec.slippage_bps),
        tuple((b, s, _h(x)) for b, s, x in rec.dividends),
        tuple((b, _h(x)) for b, x in rec.interest),
    )
    return Canon(decisions, fills, ledger, full)


def first_diff(a: Sequence[Item], b: Sequence[Item]) -> int | None:
    """The bar of the first item at which two projections differ, or None if identical."""
    for x, y in zip(a, b, strict=False):
        if x.key != y.key:
            return min(x.bar, y.bar)
    if len(a) == len(b):
        return None
    longer = a if len(a) > len(b) else b
    return longer[min(len(a), len(b))].bar


def _upto(items: Sequence[Item], theta: Instant) -> list[Item]:
    return [i for i in items if i.time <= theta]


def _before(items: Sequence[Item], theta: Instant) -> list[Item]:
    return [i for i in items if i.time < theta]


def _earliest(*bars: int | None) -> int | None:
    found = [b for b in bars if b is not None]
    return min(found) if found else None


def prefix_diff(base: Canon, pert: Canon, c: int, *, by_exec_time: bool = False) -> int | None:
    """First differing bar after a cut at c, or None.

    By default, bar-indexed: decisions, fills and ledger rows with bar <= c. With
    ``by_exec_time``, the fill-time rule at theta = (c+1, 09:15) instead, which also
    covers a decision at bar c+1 executing at that open.
    """
    if by_exec_time:
        return _suffix_check(base, pert, (c + 1, OPEN_MIN))

    def head(items: tuple[Item, ...]) -> list[Item]:
        return [i for i in items if i.bar <= c]

    return _earliest(
        first_diff(head(base.decisions), head(pert.decisions)),
        first_diff(head(base.fills), head(pert.fills)),
        first_diff(head(base.ledger), head(pert.ledger)),
    )


def _suffix_check(base: Canon, pert: Canon, theta: Instant) -> int | None:
    """The fill-time rule at theta: decisions up to theta, fills and ledger rows before it."""
    return _earliest(
        first_diff(_upto(base.decisions, theta), _upto(pert.decisions, theta)),
        first_diff(_before(base.fills, theta), _before(pert.fills, theta)),
        first_diff(_before(base.ledger, theta), _before(pert.ledger, theta)),
    )


# ------------------------------------------------------------ perturbations


def corrupt_suffix(market: Market, c: int, mode: str, rng: random.Random) -> Market:
    """Corrupt every field of every symbol on bars c+1 .. n-1. The result is not validated.

    ``shuffle`` and ``reverse`` reorder whole suffix bars (one order for all symbols), so
    each bar's OHLCV stays together.
    """
    if mode not in MODES:
        raise ValueError(f"unknown corruption mode {mode!r}; expected one of {MODES}")
    n = len(market)
    order = list(range(c + 1, n))
    if mode == "shuffle":
        rng.shuffle(order)
    elif mode == "reverse":
        order.reverse()

    def column(col: tuple[float, ...]) -> tuple[float, ...]:
        head, tail = col[: c + 1], col[c + 1 :]
        if mode == "x100":
            return head + tuple(x * 100.0 for x in tail)
        if mode == "nan":
            return head + (math.nan,) * len(tail)
        if mode == "zero":
            return head + (0.0,) * len(tail)
        return head + tuple(col[j] for j in order)

    bars = tuple(Bars(*(column(getattr(b, f)) for f in FIELDS)) for b in market.bars)
    return replace(market, bars=bars)


def perturb_bar(bar: BarTuple, fields: frozenset[str], rng: random.Random) -> BarTuple:
    """A valid bar in which exactly the named fields move; the others keep their values.

    A perturbed high (low) stretches beyond every fixed price; a perturbed open or close
    is redrawn inside the new [low, high]. Volume scales by a log-uniform factor.
    """
    o, h, lo, c, v = bar
    u1 = rng.uniform(*HIGH_LOW_STRETCH)
    u2 = rng.uniform(*HIGH_LOW_STRETCH)
    v_close = rng.uniform(*INSIDE_RANGE)
    v_open = rng.uniform(*INSIDE_RANGE)
    w = math.exp(rng.uniform(math.log(VOLUME_FACTOR[0]), math.log(VOLUME_FACTOR[1])))
    fixed = [x for name, x in (("open", o), ("close", c)) if name not in fields]
    new_h = max([h, *fixed]) * (1.0 + u1) if "high" in fields else h
    new_lo = min([lo, *fixed]) * (1.0 - u2) if "low" in fields else lo

    def inside(frac: float) -> float:
        return min(new_h, max(new_lo, new_lo + frac * (new_h - new_lo)))

    new_c = inside(v_close) if "close" in fields else c
    new_o = inside(v_open) if "open" in fields else o
    new_v = v * w if "volume" in fields else v
    return (new_o, new_h, new_lo, new_c, new_v)


def perturb_samebar(market: Market, t: int, fields: frozenset[str], rng: random.Random) -> Market:
    """``perturb_bar`` on bar t of every symbol, with independent draws per symbol."""
    changes: dict[tuple[str, str, str, int], float] = {}
    for sym, b in zip(market.symbols, market.bars, strict=True):
        old: BarTuple = (b.open[t], b.high[t], b.low[t], b.close[t], b.volume[t])
        new = perturb_bar(old, fields, rng)
        for name, x in zip(FIELDS, new, strict=True):
            if name in fields:
                changes[("bar", sym, name, t)] = x
    return market.with_values(changes)


# ------------------------------------------------------------ sampling and tallies


class _Tally:
    """Counts for one probe; a sample is live, detected, or an error."""

    __slots__ = ("detected", "errors", "first", "kinds", "live", "names", "samples")

    def __init__(self) -> None:
        self.samples = self.live = self.detected = self.errors = 0
        self.first: int | None = None
        self.kinds: Counter[str] = Counter()  # "kind:live" and "kind:hit" counts
        self.names: Counter[str] = Counter()  # exception type names

    def error(self, name: str) -> None:
        self.samples += 1
        self.errors += 1
        self.names[name] += 1

    def draw(
        self, live: dict[str, bool], hits: dict[str, int | None], raised: Sequence[str]
    ) -> None:
        """One draw that ran several perturbations, keyed by kind.

        It is one sample however many of them raised, live if any was live, detected if any
        hit, and also an error if any raised, so one draw can count as both.
        """
        self.samples += 1
        self.errors += bool(raised)
        self.names.update(raised)
        self.live += any(live.values())
        self.kinds.update(f"{k}:live" for k, on in live.items() if on)
        self.kinds.update(f"{k}:hit" for k, bar in hits.items() if bar is not None)
        first = _earliest(*hits.values())
        if first is not None:
            self.detected += 1
            self.first = _earliest(first, self.first)

    def outcome(self, kind: str, live: bool, first: int | None) -> None:
        self.samples += 1
        if live:
            self.live += 1
            self.kinds[f"{kind}:live"] += 1
        if first is not None:
            self.detected += 1
            self.kinds[f"{kind}:hit"] += 1
            self.first = first if self.first is None else min(self.first, first)

    def result(self, probe: str) -> ProbeResult:
        kinds = sorted({k.split(":")[0] for k in self.kinds})
        parts = [f"{k} {self.kinds[k + ':hit']}/{self.kinds[k + ':live']}" for k in kinds]
        detail = "detected/live by kind: " + (", ".join(parts) if parts else "none")
        if self.names:
            errs = ", ".join(f"{n} x{c}" for n, c in sorted(self.names.items()))
            detail += f"; errors: {errs}"
        return probe_result(
            probe, self.samples, self.live, self.detected, self.errors, self.first, detail
        )


def _attempt(backtest: Backtest, market: Market) -> Canon | str:
    """The canonical record of a perturbed run, or the exception type name if it raised."""
    try:
        return canonical(backtest(market))
    except Exception as exc:  # any failure under corruption is no evidence, never a FAIL
        return type(exc).__name__


def _future(backtest: Backtest, market: Market, base: Canon, ff: int, rng: random.Random) -> _Tally:
    """The conventional suffix check: corrupt bars after c, compare bars <= c.

    Blind by construction to a decision at bar c+1 that executes at the open of c+1 yet
    reads close[c+1] (a same-open fill): that decision is not in the compared prefix.
    F-samebar catches it.
    """
    tally = _Tally()
    c = rng.randint(ff, len(market) - 2)
    mode = rng.choice(MODES)
    pert = _attempt(backtest, corrupt_suffix(market, c, mode, rng))
    if isinstance(pert, str):
        tally.error(pert)
    else:
        tally.outcome(mode, pert.full != base.full, prefix_diff(base, pert, c))
    return tally


def _truncate(
    backtest: Backtest, market: Market, base: Canon, ff: int, rng: random.Random
) -> _Tally:
    """Rerun on ``market.truncate(c+1)`` and compare bars <= c, bar-indexed like F-future.

    A market cut at c+1 has no bar c+1, so a run on it cannot emit an item for that bar;
    comparing by execution time instead would fail a causal same-open engine on absence.
    """
    tally = _Tally()
    c = rng.randint(ff, len(market) - 2)
    pert = _attempt(backtest, market.truncate(c + 1))
    if isinstance(pert, str):
        tally.error(pert)
        return tally
    tally.outcome("cut", any(i.bar <= c for i in base.fills), prefix_diff(base, pert, c))
    return tally


def _fills_not_reading(
    items: Sequence[Item], tau: Instant, t: int, fields: frozenset[str]
) -> list[Item]:
    """Fills up to tau, minus those at bar t whose rule may read a perturbed field.

    What a rule may read comes from ``FILL_RULES``, not from the fill's own declaration.
    """
    return [i for i in _upto(items, tau) if not (i.bar == t and i.inputs & fields)]


def _forbidden_groups() -> tuple[tuple[frozenset[str], frozenset[str]], ...]:
    """Distinct non-empty U_r sets for non-open fill rules, paired with the rules sharing U_r."""
    groups: dict[frozenset[str], set[str]] = {}
    for rule, (minute, allowed) in FILL_RULES.items():
        if rule == "open":
            continue
        forbidden = frozenset(f for f in FIELDS if PRINT_MIN[f] >= minute) - allowed
        if forbidden:
            groups.setdefault(forbidden, set()).add(rule)
    return tuple(
        (forbidden, frozenset(rules))
        for forbidden, rules in sorted(groups.items(), key=lambda kv: sorted(kv[0]))
    )


_RULE_FORBIDDEN: tuple[tuple[frozenset[str], frozenset[str]], ...] = _forbidden_groups()


def _bar_rule_fills(items: Sequence[Item], t: int, rules: frozenset[str]) -> list[Item]:
    """Fills at bar ``t`` whose fill rule belongs to ``rules``."""
    return [i for i in items if i.bar == t and i.rule in rules]


def _anchor(base: Canon, rules: frozenset[str], t: int, rng: random.Random) -> int:
    """The bar for one fill-anchored draw: an even mixture of two populations.

    Half the draws land on a bar where the baseline fills under ``rules``. Those are rare
    (a stop touch), so a uniform bar almost never finds one. The other half land where such
    a fill could have happened but did not, because a leak can also withhold a fill: a bar
    carrying a position in for stops and targets, and the uniform bar ``t`` for the rest.
    Each draw is an iid draw from that stated mixture, so the interval stays valid.
    """
    filled = sorted({i.bar for i in base.fills if i.rule in rules})
    if rules <= {"stop", "target"}:
        first = min((i.bar for i in base.fills), default=0)
        idle = [i.bar + 1 for i in base.ledger[:-1] if i.key[2] and i.bar >= first]
    else:
        idle = []
    if filled and rng.random() < 0.5:
        return filled[rng.randrange(len(filled))]
    return idle[rng.randrange(len(idle))] if idle else t


def _samebar(
    backtest: Backtest, market: Market, base: Canon, ff: int, rng: random.Random
) -> _Tally:
    """Same-bar fields at a random bar t drawn from [ff, n - 1].

    For a fill of rule r executing at minute m on bar t, the forbidden fields are
    ``U_r = {f : PRINT_MIN[f] >= m} - FILL_RULES[r].inputs``:

    - open (09:15): {high, low, close, volume}  (enforced by (a))
    - stop, target (09:15): {close, volume}     (enforced by (c))
    - close (15:30): {high, low, volume}        (enforced by (c))

    Three perturbations per draw:
    (a) per execution instant tau at t, S minus open (where S is the set of bar-t fields
    printing at or after tau): decisions up to tau and fills up to tau not reading any
    perturbed field must not move;
    (b) per tau, all of S (open included): decisions up to tau must not move;
    (c) for each distinct non-empty U_r over non-open rules in ``FILL_RULES``, perturb
    exactly U_r at the bar ``_anchor`` draws and compare that bar's fills of the rules
    sharing U_r (fills that appear or vanish count).

    (a) and (b) are live when the perturbation moves anything in the record, (c) only when
    there is a fill of those rules to compare. The three share one draw and count as one
    sample, reported by kind in the detail. An
    exception in one perturbation does not discard what the others found.
    """
    tally = _Tally()
    t = rng.randint(ff, len(market) - 1)
    taus = sorted(
        {i.time for i in base.decisions if i.time[0] == t}
        | {i.time for i in base.fills if i.time[0] == t}
    )
    live = {"a": False, "b": False, "c": False}
    hits: dict[str, int | None] = {"a": None, "b": None, "c": None}
    raised: list[str] = []

    def run(kind: str, bar: int, fields: frozenset[str]) -> Canon | None:
        got = _attempt(backtest, perturb_samebar(market, bar, fields, rng))
        if isinstance(got, str):
            raised.append(got)
            return None
        if kind != "c":
            live[kind] = live[kind] or got.full != base.full
        return got

    for tau in taus:
        s_fields = frozenset(f for f in FIELDS if PRINT_MIN[f] >= tau[1])
        a_fields = s_fields - {"open"}
        pa = run("a", t, a_fields)
        if pa is not None:
            hits["a"] = _earliest(
                hits["a"],
                first_diff(_upto(base.decisions, tau), _upto(pa.decisions, tau)),
                first_diff(
                    _fills_not_reading(base.fills, tau, t, a_fields),
                    _fills_not_reading(pa.fills, tau, t, a_fields),
                ),
            )
        if s_fields == a_fields:
            continue  # at the close S has no open, so (a) already covers (b)
        pb = run("b", t, s_fields)
        if pb is not None:
            hits["b"] = _earliest(
                hits["b"], first_diff(_upto(base.decisions, tau), _upto(pb.decisions, tau))
            )
    for u_fields, rules in _RULE_FORBIDDEN:
        t_c = _anchor(base, rules, t, rng)
        pc = run("c", t_c, u_fields)
        if pc is not None:
            before = _bar_rule_fills(base.fills, t_c, rules)
            after = _bar_rule_fills(pc.fills, t_c, rules)
            # An equity mark that moves with the close is no evidence about a fill, so (c)
            # is live only when either run has a fill of these rules on the bar.
            live["c"] = live["c"] or bool(before or after)
            hits["c"] = _earliest(hits["c"], first_diff(before, after))
    tally.draw(live, hits, raised)
    return tally


def _aux(backtest: Backtest, market: Market, base: Canon, ff: int, rng: random.Random) -> _Tally:
    tally = _Tally()
    k = rng.randrange(len(market.aux))
    series = market.aux[k]
    theta = series.known_at[rng.randint(0, len(market) - 1)]
    u = rng.uniform(*AUX_BUMP)
    values = tuple(
        x * (1.0 + u) if known >= theta else x
        for x, known in zip(series.values, series.known_at, strict=True)
    )
    aux = (*market.aux[:k], replace(series, values=values), *market.aux[k + 1 :])
    pert = _attempt(backtest, replace(market, aux=aux))
    if isinstance(pert, str):
        tally.error(pert)
    else:
        tally.outcome(series.name, pert.full != base.full, _suffix_check(base, pert, theta))
    return tally


def _actions(
    backtest: Backtest, market: Market, base: Canon, ff: int, rng: random.Random
) -> _Tally:
    tally = _Tally()
    announce = market.actions[rng.randrange(len(market.actions))].announce_index
    theta = (announce, CLOSE_MIN)
    if rng.random() < 0.5:
        kind = "drop"
        actions = tuple(a for a in market.actions if a.announce_index < announce)
    else:
        kind = "alter"
        u = rng.uniform(*ACTION_BUMP)
        actions = tuple(
            replace(a, value=a.value * (1.0 + u)) if a.announce_index >= announce else a
            for a in market.actions
        )
    pert = _attempt(backtest, replace(market, actions=actions))
    if isinstance(pert, str):
        tally.error(pert)
    else:
        tally.outcome(kind, pert.full != base.full, _suffix_check(base, pert, theta))
    return tally


_SampleFn = Callable[[Backtest, Market, Canon, int, random.Random], _Tally]


def run_probes(
    backtest: Backtest, market: Market, baseline: RunRecord, *, r: int, seed: int
) -> tuple[ProbeResult, ...]:
    """The five causal probes, r samples each, from one ``random.Random(seed)``."""
    rng = random.Random(seed)
    base = canonical(baseline)
    n = len(market)
    ff = min((f.bar for f in baseline.fills), default=None)
    absent = {"F-aux": not market.aux, "F-actions": not market.actions}
    plan: tuple[tuple[str, _SampleFn], ...] = (
        ("F-future", _future),
        ("F-truncate", _truncate),
        ("F-samebar", _samebar),
        ("F-aux", _aux),
        ("F-actions", _actions),
    )
    results: list[ProbeResult] = []
    for probe, sample in plan:
        if absent.get(probe, False):
            results.append(probe_result(probe, 0, 0, 0, 0, None, "data class absent", True))
            continue
        # Suffix cuts come from [ff, n-2] and same-bar draws from [ff, n-1]; if the baseline
        # never fills before its last bar, suffix cuts are empty.
        if ff is None or ff > n - 2:
            results.append(probe_result(probe, 0, 0, 0, 0, None, "no baseline fill before the end"))
            continue
        total = _Tally()
        for _ in range(r):
            _merge(total, sample(backtest, market, base, ff, rng))
        results.append(total.result(probe))
    return tuple(results)


def _merge(into: _Tally, one: _Tally) -> None:
    into.samples += one.samples
    into.live += one.live
    into.detected += one.detected
    into.errors += one.errors
    into.kinds.update(one.kinds)
    into.names.update(one.names)
    if one.first is not None:
        into.first = one.first if into.first is None else min(into.first, one.first)
