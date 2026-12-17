"""Tests for btforensics.integrity.stats."""

from __future__ import annotations

import math
from typing import Any

import pytest

from btforensics.integrity.stats import (
    beta_ppf,
    betainc_regularized,
    clopper_pearson,
    detection_bound,
)


@pytest.mark.parametrize(
    ("k", "n", "expected_lower", "expected_upper"),
    [
        (0, 10, 0.0, 0.3085),
        (5, 10, 0.1871, 0.8129),
        (10, 10, 0.6915, 1.0),
        (1, 20, 0.0013, 0.2487),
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


def test_betainc_known_values() -> None:
    assert betainc_regularized(2.0, 2.0, 0.5) == pytest.approx(0.5, abs=1e-12)
    assert betainc_regularized(1.0, 1.0, 0.3) == pytest.approx(0.3, abs=1e-12)
    assert betainc_regularized(1.0, 3.0, 0.2) == pytest.approx(1.0 - (1.0 - 0.2) ** 3, abs=1e-12)
    assert betainc_regularized(1.0, 3.0, 0.8) == pytest.approx(1.0 - (1.0 - 0.8) ** 3, abs=1e-12)
    assert betainc_regularized(2.0, 3.0, 0.0) == 0.0
    assert betainc_regularized(2.0, 3.0, 1.0) == 1.0


@pytest.mark.parametrize("a", [0.5, 1.0, 2.0, 5.0])
@pytest.mark.parametrize("b", [0.5, 1.0, 2.0, 5.0])
@pytest.mark.parametrize("q", [0.025, 0.5, 0.975])
def test_beta_ppf_inverts_betainc(a: float, b: float, q: float) -> None:
    x = beta_ppf(q, a, b)
    assert 0.0 <= x <= 1.0
    assert betainc_regularized(a, b, x) == pytest.approx(q, abs=1e-9)


def test_beta_ppf_endpoints() -> None:
    assert beta_ppf(0.0, 2.0, 3.0) == 0.0
    assert beta_ppf(1.0, 2.0, 3.0) == 1.0


@pytest.mark.parametrize(
    ("func", "args"),
    [
        (betainc_regularized, (0.0, 1.0, 0.5)),
        (betainc_regularized, (-1.0, 1.0, 0.5)),
        (betainc_regularized, (1.0, 0.0, 0.5)),
        (betainc_regularized, (1.0, -2.0, 0.5)),
        (betainc_regularized, (math.nan, 1.0, 0.5)),
        (betainc_regularized, (1.0, math.inf, 0.5)),
        (betainc_regularized, (1.0, 1.0, -0.01)),
        (betainc_regularized, (1.0, 1.0, 1.01)),
        (betainc_regularized, (1.0, 1.0, math.nan)),
        (beta_ppf, (-0.1, 1.0, 1.0)),
        (beta_ppf, (1.1, 1.0, 1.0)),
        (beta_ppf, (math.nan, 1.0, 1.0)),
        (beta_ppf, (0.5, 0.0, 1.0)),
        (beta_ppf, (0.5, 1.0, -1.0)),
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
