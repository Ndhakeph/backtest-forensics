"""Full 2^k factorial runner and response helpers for backtest attribution.

Runs every coalition of up to 6 toggles over a base ``Setup`` in deterministic bitmask
order and records the resulting scalar response in a ``FactorialTable``. Non-finite
responses are stored as ``None`` so callers can inspect which cells failed before
Shapley attribution raises ``AttributionError``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from btforensics.costs import CostModel
from btforensics.data import Market
from btforensics.engine.config import ExecutionConfig
from btforensics.engine.record import RunRecord
from btforensics.engine.run import make_backtest
from btforensics.engine.strategy import Strategy
from btforensics.integrity.invariants import recompute_metrics

ANN_TRUE = 252.0
MAX_FACTORS = 6

Response = Callable[[RunRecord], float]


class AttributionError(ValueError):
    """Raised when a factorial table or attribution cross-check is invalid."""


@dataclass(frozen=True, slots=True)
class Setup:
    """Complete backtest configuration: strategy, execution config, costs, initial cash."""

    strategy: Strategy
    cfg: ExecutionConfig
    costs: CostModel
    initial_cash: float = 1_000_000.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.initial_cash) and self.initial_cash > 0.0):
            raise ValueError(f"initial_cash={self.initial_cash!r} must be finite and positive")


@dataclass(frozen=True, slots=True)
class Factor:
    """One named toggle transforming a ``Setup`` into a modified ``Setup``."""

    name: str
    apply: Callable[[Setup], Setup]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("factor name must be non-empty")


@dataclass(frozen=True, slots=True)
class FactorialTable:
    """Results of a 2^k factorial over ``factors``, keyed by coalition frozensets.

    Coalitions are subsets of ``factors``. Invalid (non-finite) cells are represented as
    ``None`` and rejected by Shapley and dividend attribution with ``AttributionError``.
    """

    factors: tuple[str, ...]
    values: Mapping[frozenset[str], float | None]

    def __post_init__(self) -> None:
        if len(self.factors) > MAX_FACTORS:
            raise AttributionError(
                f"at most {MAX_FACTORS} factors supported, got {len(self.factors)}"
            )
        if len(set(self.factors)) != len(self.factors):
            raise AttributionError(f"duplicate factor names in {self.factors!r}")


def coalitions(factors: Sequence[str]) -> tuple[frozenset[str], ...]:
    """Enumerate all 2^k coalitions of ``factors`` in deterministic bitmask order.

    Bit ``i`` corresponds to ``factors[i]``, so mask 0 is the empty coalition and mask
    ``(1 << k) - 1`` is the grand coalition.
    """
    k = len(factors)
    return tuple(
        frozenset(factors[i] for i in range(k) if mask & (1 << i)) for mask in range(1 << k)
    )


def ann_log_return(rec: RunRecord) -> float:
    """Annualised log return ``ln(E_last / initial_cash) * 252 / n`` from the ledger.

    Uses the true daily annualisation factor ``ANN_TRUE = 252.0`` and reads only
    ``rec.ledger`` and ``rec.initial_cash``, never ``rec.metrics``. Returns ``math.nan``
    when the ledger is empty or when final equity or initial cash is not finite and
    positive.
    """
    n = len(rec.ledger)
    if n == 0:
        return math.nan
    e_last = rec.ledger[-1].equity
    initial = rec.initial_cash
    if not (math.isfinite(e_last) and math.isfinite(initial) and e_last > 0.0 and initial > 0.0):
        return math.nan
    return math.log(e_last / initial) * ANN_TRUE / n


def sharpe_excess(rec: RunRecord, market: Market) -> float:
    """Excess-return Sharpe ratio recomputed independently from ledger equity and market.

    Reuses ``btforensics.integrity.invariants.recompute_metrics`` rather than trusting
    ``rec.metrics.sharpe``, so metric defects (such as wrong annualisation or omitting
    the risk-free rate) cannot contaminate attribution. Returns ``math.nan`` when the
    ledger is empty or excess-return Sharpe is undefined (for example flat equity).
    """
    if not rec.ledger:
        return math.nan
    return recompute_metrics(rec, market).get("sharpe", math.nan)


def run_factorial(
    market: Market,
    base: Setup,
    factors: Sequence[Factor],
    response: Response,
) -> FactorialTable:
    """Evaluate all 2^k factor combinations on ``market`` in deterministic bitmask order.

    For each coalition mask in ``0 .. (1 << k) - 1``, active factors are applied to
    ``base`` in the order they appear in ``factors``, a fresh backtest is executed via
    ``make_backtest``, and ``response(rec)`` is recorded. Non-finite responses are stored
    as ``None`` in the returned ``FactorialTable``.

    Raises:
        AttributionError: If more than ``MAX_FACTORS`` (6) factors are given or if
            factor names are not unique.
    """
    k = len(factors)
    if k > MAX_FACTORS:
        raise AttributionError(f"at most {MAX_FACTORS} factors supported, got {k}")
    names = tuple(f.name for f in factors)
    if len(set(names)) != k:
        raise AttributionError(f"duplicate factor names in {names!r}")

    values: dict[frozenset[str], float | None] = {}
    for mask in range(1 << k):
        coalition = frozenset(names[i] for i in range(k) if mask & (1 << i))
        setup = base
        for i in range(k):
            if mask & (1 << i):
                setup = factors[i].apply(setup)
        rec = make_backtest(
            setup.strategy,
            setup.cfg,
            setup.costs,
            setup.initial_cash,
        )(market)
        val = float(response(rec))
        values[coalition] = val if math.isfinite(val) else None

    return FactorialTable(factors=names, values=values)


__all__ = [
    "ANN_TRUE",
    "MAX_FACTORS",
    "AttributionError",
    "Factor",
    "FactorialTable",
    "Response",
    "Setup",
    "ann_log_return",
    "coalitions",
    "run_factorial",
    "sharpe_excess",
]
