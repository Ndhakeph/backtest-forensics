"""ExecutionConfig: the defaults are the clean reference engine; bad values are rejected."""

from __future__ import annotations

import dataclasses

import pytest

from btforensics.engine import REFERENCE, ExecutionConfig


def test_config_defaults_are_the_reference() -> None:
    cfg = ExecutionConfig()
    assert cfg == REFERENCE
    assert cfg.fill_timing == "next_open"
    assert cfg.fill_price == "reference"
    assert cfg.slippage_bps == 5.0
    assert cfg.slippage_sign_bug is False
    assert cfg.debit_fees is True
    assert cfg.size_with_costs is True
    assert cfg.clamp_cash_at_zero is False
    assert cfg.position_from_ordered_qty is False
    assert cfg.stop_fill == "gap_aware"
    assert cfg.stop_trigger == "intrabar"
    assert cfg.participation == 0.10
    assert cfg.cap_volume == "trailing20"
    assert cfg.adjustment == "forward_causal"
    assert cfg.fill_series == "raw"
    assert cfg.window == "trailing"
    assert cfg.zscore == "expanding"
    assert cfg.signal_shift == 0
    assert cfg.rf_from == "published"
    assert cfg.ann_factor == 252.0
    assert cfg.sharpe_on_excess is True
    assert cfg.cash_yield is True
    assert cfg.stop_pct is None
    assert cfg.target_pct is None
    assert cfg.mark_at == "close"
    assert cfg.sharpe_ddof == 0
    assert cfg.dd_peak == "first_equity"


def test_config_is_frozen_and_hashable() -> None:
    cfg = ExecutionConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.slippage_bps = 0.0  # type: ignore[misc]
    assert hash(cfg) == hash(ExecutionConfig())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fill_timing": "tomorrow"},
        {"fill_price": "best"},
        {"stop_fill": "never"},
        {"stop_trigger": "open"},
        {"cap_volume": "none"},
        {"adjustment": "vendor"},
        {"fill_series": "both"},
        {"window": "left"},
        {"zscore": "rolling"},
        {"rf_from": "never"},
        {"mark_at": "low"},
        {"sharpe_ddof": 2},
        {"sharpe_ddof": True},
        {"dd_peak": "zero"},
        {"slippage_bps": -1.0},
        {"slippage_bps": float("nan")},
        {"participation": 0.0},
        {"participation": float("inf")},
        {"ann_factor": 0.0},
        {"stop_pct": 0.0},
        {"stop_pct": 1.0},
        {"target_pct": -0.1},
        {"target_pct": float("nan")},
    ],
)
def test_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ExecutionConfig(**kwargs)  # type: ignore[arg-type]
