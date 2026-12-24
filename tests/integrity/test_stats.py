"""Tests for btforensics.integrity.stats."""

from __future__ import annotations

import math
from typing import Any

import pytest

from btforensics.integrity import stats
from btforensics.integrity.stats import clopper_pearson, detection_bound, miss_probability


@pytest.mark.parametrize(
    ("k", "n", "expected_lower", "expected_upper"),
    [
        (0, 10, 0.0, 0.3085),
        (5, 10, 0.1871, 0.8129),
        (10, 10, 0.6915, 1.0),
        (1, 20, 0.0013, 0.2487),
        (32, 32, 0.8911, 1.0),
    ],
)
def test_clopper_pearson_matches_reference_values(
    k: int,
    n: int,
    expected_lower: float,
    expected_upper: float,
) -> None:
    lower, upper = clopper_pearson(k, n, alpha=0.05)
    assert lower == pytest.approx(expected_lower, abs=5e-5)
    assert upper == pytest.approx(expected_upper, abs=5e-5)


@pytest.mark.parametrize("n", [1, 7, 32, 1000, 5000])
def test_all_or_nothing_limits_have_a_closed_form(n: int) -> None:
    """With k = n the lower limit solves p**n = alpha/2; with k = 0 the upper is its mirror."""
    edge = 0.025 ** (1.0 / n)
    assert clopper_pearson(n, n)[0] == pytest.approx(edge, abs=1e-9)
    assert clopper_pearson(0, n)[1] == pytest.approx(1.0 - edge, abs=1e-9)


def test_large_n_half_is_symmetric_and_near_the_normal_interval() -> None:
    lower, upper = clopper_pearson(2500, 5000)
    assert lower == pytest.approx(1.0 - upper, abs=1e-9)
    half = 1.959964 * math.sqrt(0.25 / 5000)
    assert lower == pytest.approx(0.5 - half, abs=5e-4)
    assert upper == pytest.approx(0.5 + half, abs=5e-4)


def test_only_the_interval_and_the_bound_are_public() -> None:
    assert stats.__all__ == ["clopper_pearson", "detection_bound"]
    assert not hasattr(stats, "betainc_regularized")
    assert not hasattr(stats, "beta_ppf")


@pytest.mark.parametrize(
    ("func", "args"),
    [
        (clopper_pearson, (0, 0, 0.05)),
        (clopper_pearson, (0, -5, 0.05)),
        (clopper_pearson, (-1, 10, 0.05)),
        (clopper_pearson, (11, 10, 0.05)),
        (clopper_pearson, (5, 10, 0.0)),
        (clopper_pearson, (5, 10, 1.0)),
        (clopper_pearson, (5, 10, -0.05)),
        (clopper_pearson, (5, 10, 1.05)),
        (clopper_pearson, (5, 10, math.nan)),
        (detection_bound, (-0.01, 10)),
        (detection_bound, (1.01, 10)),
        (detection_bound, (math.nan, 10)),
        (detection_bound, (0.1, -1)),
    ],
)
def test_invalid_arguments_raise(func: Any, args: tuple[Any, ...]) -> None:
    with pytest.raises(ValueError):
        func(*args)


def test_detection_bound() -> None:
    assert detection_bound(0.1, 20) == pytest.approx(1.0 - 0.9**20, abs=1e-12)
    assert detection_bound(0.0, 5) == 0.0
    assert detection_bound(0.5, 0) == 0.0
    assert detection_bound(1.0, 3) == 1.0


def test_miss_probability_complements_the_detection_bound() -> None:
    for share in (0.0, 0.01, 0.1, 1.0):
        for draws in (0, 1, 32):
            want = 1.0 - detection_bound(share, draws)
            assert miss_probability(share, draws) == pytest.approx(want, abs=1e-12)
    for args in ((-0.1, 3), (1.1, 3), (math.nan, 3), (0.5, -1)):
        with pytest.raises(ValueError):
            miss_probability(*args)
