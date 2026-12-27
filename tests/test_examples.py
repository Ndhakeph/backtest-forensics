"""The quickstart's two targets behave as the README says."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from btforensics import examples
from btforensics.engine.fixtures import fixture_gbm
from btforensics.integrity.certify import certify


@pytest.mark.slow
def test_reference_passes_and_the_same_open_leak_fails_only_the_fill_time_rule() -> None:
    clean = certify(examples.reference, fixture_gbm(), r=32, seed=0, sweep=40)
    leak = certify(examples.same_open_leak, fixture_gbm(), r=32, seed=0, sweep=40)
    assert clean.verdict == "PASS"
    assert leak.verdict == "FAIL"
    assert "F-samebar" in leak.failing()
    assert "F-future" not in leak.failing()


def test_the_command_finds_a_backtest_in_the_current_folder(tmp_path: Path) -> None:
    (tmp_path / "mybacktest.py").write_text(
        "from btforensics.examples import same_open_leak as run\n", encoding="utf-8"
    )
    btf = Path(sys.executable).with_name("btf")
    args = [
        "certify",
        "mybacktest:run",
        "--market",
        "fixture_gbm",
        "--r",
        "4",
        "--sweep",
        "4",
        "--out",
        "out",
    ]
    done = subprocess.run([btf, *args], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert "cannot import" not in done.stderr
    assert done.returncode == 1  # it ran, and the leak was found
    assert (tmp_path / "out" / "report.md").exists()
