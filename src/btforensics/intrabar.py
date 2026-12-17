"""Intrabar ambiguity: what daily bars cannot tell you, reported as an interval.

When a long position's stop and target both lie inside a bar's [low, high] and the open
lies strictly between them, daily data cannot say which printed first. The engine
resolves such bars pessimistically by default (stop first). This module reruns the
backtest with the optimistic resolution (target first) and reports each metric as an
interval, plus the bars where the two runs part.

The bound is exact for the engine's rules: one position per symbol, no same-bar
re-entry, and gap-aware fills (a bar that opens through a level fills at the open under
both resolutions, so gaps never widen the interval). With same-bar re-entry the two-path
interval would not bound all outcomes; the engine forbids re-entry for this reason.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from btforensics.data.market import Market
from btforensics.engine.config import ExecutionConfig
from btforensics.engine.record import Backtest, RunRecord


@dataclass(frozen=True, slots=True)
class IntrabarInterval:
    """Per-metric (pessimistic, optimistic) bounds and the bars where the runs differ."""

    bounds: Mapping[str, tuple[float, float]]
    ambiguous_bars: tuple[int, ...]


def interval(
    backtest_for: Callable[[ExecutionConfig], Backtest], cfg: ExecutionConfig, market: Market
) -> IntrabarInterval:
    """Run both intrabar resolutions and return metric intervals as (low, high)."""
    worst = backtest_for(dataclasses.replace(cfg, intrabar="stop_first"))(market)
    best = backtest_for(dataclasses.replace(cfg, intrabar="target_first"))(market)
    bounds = {
        key: (
            min(worst.metrics[key], best.metrics[key]),
            max(worst.metrics[key], best.metrics[key]),
        )
        for key in worst.metrics
    }
    return IntrabarInterval(bounds=bounds, ambiguous_bars=_divergent_exit_bars(worst, best))


def _divergent_exit_bars(a: RunRecord, b: RunRecord) -> tuple[int, ...]:
    exits_a = {(f.bar, f.symbol): f.rule for f in a.fills if f.rule in ("stop", "target")}
    exits_b = {(f.bar, f.symbol): f.rule for f in b.fills if f.rule in ("stop", "target")}
    keys = set(exits_a) | set(exits_b)
    return tuple(
        sorted({bar for bar, sym in keys if exits_a.get((bar, sym)) != exits_b.get((bar, sym))})
    )
