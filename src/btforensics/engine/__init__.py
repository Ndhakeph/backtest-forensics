"""The reference engine: every catalogue defect is a field of one frozen config.

The engine is not causal by construction: strategies precompute on the whole series.
The certifier, given only ``Backtest = Callable[[Market], RunRecord]``, checks causality.
"""

from btforensics.engine.adjust import adjustment_factors, forward_causal, full_sample_back
from btforensics.engine.config import REFERENCE, ExecutionConfig
from btforensics.engine.record import (
    METRIC_KEYS,
    Backtest,
    Decision,
    Fill,
    FillRule,
    LedgerRow,
    Metrics,
    RunRecord,
)
from btforensics.engine.run import make_backtest
from btforensics.engine.strategy import Strategy, ZMeanReversion, ZState

__all__ = [
    "METRIC_KEYS",
    "REFERENCE",
    "Backtest",
    "Decision",
    "ExecutionConfig",
    "Fill",
    "FillRule",
    "LedgerRow",
    "Metrics",
    "RunRecord",
    "Strategy",
    "ZMeanReversion",
    "ZState",
    "adjustment_factors",
    "forward_causal",
    "full_sample_back",
    "make_backtest",
]
