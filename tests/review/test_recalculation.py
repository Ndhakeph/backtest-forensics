"""The statistics and charges still match what another AI worked out from the specification."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import recalculation


def test_every_value_that_was_recalculated_matches() -> None:
    assert recalculation.compare() == (757, 346, [])


def test_a_wrong_value_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    mine = recalculation.ours()
    mine["E_intervals"]["b1"]["high"] += 1e-4
    mine["F_fees"]["x1"]["stt"] = "124.00"
    monkeypatch.setattr(recalculation, "ours", lambda: mine)
    given, _, wrong = recalculation.compare()
    assert given == 757
    assert [line.split(":")[0] for line in wrong] == ["E_intervals/b1/high", "F_fees/x1/stt"]
