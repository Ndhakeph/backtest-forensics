"""ExecutionConfig: one frozen switchboard where every catalogue defect is a field.

The defaults are the clean reference engine. Each mutant in the catalogue flips one or
two fields, never forks the code, so a factorial over defects is a loop over configs. The
comment on a field names the mutant that flips it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

_CHOICES: dict[str, tuple[str, ...]] = {
    "fill_timing": ("next_open", "same_open", "same_close", "next_close"),
    "cash_update": ("combined", "sequential"),
    "intrabar": ("stop_first", "target_first"),
    "fill_price": ("reference", "bar_best"),
    "stop_fill": ("gap_aware", "at_stop"),
    "stop_trigger": ("intrabar", "close_confirmed"),
    "target_fill": ("at_level", "at_high"),
    "stop_trail": ("off", "prior_high", "same_bar_high"),
    "cap_volume": ("trailing20", "same_bar"),
    "adjustment": ("forward_causal", "full_sample_back"),
    "fill_series": ("raw", "adjusted"),
    "window": ("trailing", "centred"),
    "zscore": ("expanding", "full_sample"),
    "rf_from": ("published", "auction_date"),
    "mark_at": ("close", "high"),
    "dd_peak": ("first_equity", "initial_cash"),
}


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    """Execution, sizing, signal and metric conventions. Defaults are the reference."""

    # T4 same_open, X4 same_close; next_close is the B1 boundary control (decide at the
    # previous close, execute at this close: legitimate, must not be flagged)
    fill_timing: Literal["next_open", "same_open", "same_close", "next_close"] = "next_open"
    fill_price: Literal["reference", "bar_best"] = "reference"  # X2
    slippage_bps: float = 5.0
    slippage_sign_bug: bool = False  # L2
    debit_fees: bool = True  # L1
    # E1: "sequential" writes cash = cash - notional - fee instead of cash -= notional + fee.
    # Causal and semantically equal, but not bit-equal: the last float bit may differ.
    cash_update: Literal["combined", "sequential"] = "combined"
    size_with_costs: bool = True  # L3
    clamp_cash_at_zero: bool = False  # L4 (with size_with_costs=False)
    position_from_ordered_qty: bool = False  # L5
    stop_fill: Literal["gap_aware", "at_stop"] = "gap_aware"  # X1
    stop_trigger: Literal["intrabar", "close_confirmed"] = "intrabar"  # R2
    target_fill: Literal["at_level", "at_high"] = "at_level"  # R16
    # A trailing stop sits stop_pct below the highest price since entry. "prior_high" (C9)
    # counts highs up to the previous bar, which is all anyone knows when the bar opens;
    # "same_bar_high" (R11) lifts today's stop with a high that may print after the fill.
    stop_trail: Literal["off", "prior_high", "same_bar_high"] = "off"
    participation: float = 0.10
    cap_volume: Literal["trailing20", "same_bar"] = "trailing20"  # X5
    adjustment: Literal["forward_causal", "full_sample_back"] = "forward_causal"  # T5
    fill_series: Literal["raw", "adjusted"] = "raw"  # X3
    window: Literal["trailing", "centred"] = "trailing"  # T2
    zscore: Literal["expanding", "full_sample"] = "expanding"  # T3
    signal_shift: int = 0  # T1 uses -1
    rf_from: Literal["published", "auction_date"] = "published"  # T6
    ann_factor: float = 252.0  # M1 sets 365.0 on daily bars
    sharpe_on_excess: bool = True  # M2
    cash_yield: bool = True  # idle cash earns aux "rf" when present, so T6 has a channel
    yield_per_symbol: bool = False  # R14: the daily credit sits inside the loop over symbols
    # Daily bars cannot say whether the stop or the target printed first when both lie
    # inside [low, high] and the open lies between them. "stop_first" is the pessimistic
    # reading; intrabar.interval() runs both and reports the spread.
    intrabar: Literal["stop_first", "target_first"] = "stop_first"
    stop_pct: float | None = None  # C1 arms stops and targets
    target_pct: float | None = None
    mark_at: Literal["close", "high"] = "close"  # R4
    sharpe_ddof: Literal[0, 1] = 0  # C4 (metrics convention only)
    dd_peak: Literal["first_equity", "initial_cash"] = "first_equity"  # C5 (metrics only)

    def __post_init__(self) -> None:
        for name, allowed in _CHOICES.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r} not in {allowed}")
        ddof: object = self.sharpe_ddof
        if isinstance(ddof, bool) or ddof not in (0, 1):
            raise ValueError(f"sharpe_ddof={self.sharpe_ddof!r} not in (0, 1)")
        if not (math.isfinite(self.slippage_bps) and self.slippage_bps >= 0):
            raise ValueError(f"slippage_bps={self.slippage_bps} must be finite and >= 0")
        if not (math.isfinite(self.participation) and self.participation > 0):
            raise ValueError(f"participation={self.participation} must be finite and > 0")
        if not (math.isfinite(self.ann_factor) and self.ann_factor > 0):
            raise ValueError(f"ann_factor={self.ann_factor} must be finite and > 0")
        for name in ("stop_pct", "target_pct"):
            pct = getattr(self, name)
            if pct is not None and not (math.isfinite(pct) and 0 < pct < 1):
                raise ValueError(f"{name}={pct} must be None or in (0, 1)")


REFERENCE = ExecutionConfig()
