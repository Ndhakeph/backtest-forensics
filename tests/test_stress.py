"""The stress script stays runnable. The full run is ``make stress``."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import stress


@pytest.mark.parametrize("name", ["foreign engine 0, split", "foreign engine 3, rate"])
def test_the_foreign_engine_passes(name: str) -> None:
    assert stress.score(("honest", name, 4, 0), sweep=20)[2] == "PASS"


@pytest.mark.parametrize("name", ["same-close leak, one flat decision", "dividend ignored"])
def test_deterministic_defects_fail(name: str) -> None:
    assert stress.score(("broken", name, 4, 0), sweep=20)[2] == "FAIL"


def test_report_counts_what_it_was_given(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(stress.KNOWN_MISSES, "leaks on 1 bar in 60", "a power limit")
    rows = [
        ("honest", "a", "PASS", "-"),
        ("honest", "b", "FAIL", "L1-cash"),
        ("broken", "leaks on 1 bar in 60", "PASS", "-"),
        ("broken", "c", "FAIL", "F-future"),
    ]
    text = stress.render(rows, 32, 0)
    assert "failed: 1 of 2" in text and "caught: 1 of 2" in text
    assert "- b: L1-cash" in text and "Missed: leaks on 1 bar in 60." in text
