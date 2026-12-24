"""The quickstart's two targets behave as the README says."""

from __future__ import annotations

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
