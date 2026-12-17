"""Statistical tests for backtest evaluation: Sharpe, DSR, CSCV PBO, and bootstrap."""

from __future__ import annotations

from btforensics.stats.bootstrap import stationary_bootstrap_ci
from btforensics.stats.pbo import PBOResult, pbo_cscv
from btforensics.stats.sharpe import (
    DSRSensitivityRow,
    dsr,
    dsr_sensitivity,
    expected_max_sr,
    lo_adjusted_sharpe,
    lo_eta,
    min_trl,
    n_eff_equicorrelation,
    n_eff_participation,
    psr,
    sharpe,
)

__all__ = [
    "DSRSensitivityRow",
    "PBOResult",
    "dsr",
    "dsr_sensitivity",
    "expected_max_sr",
    "lo_adjusted_sharpe",
    "lo_eta",
    "min_trl",
    "n_eff_equicorrelation",
    "n_eff_participation",
    "pbo_cscv",
    "psr",
    "sharpe",
    "stationary_bootstrap_ci",
]
