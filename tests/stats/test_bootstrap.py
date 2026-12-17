"""Tests for Politis and Romano (1994) stationary bootstrap confidence intervals."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from btforensics.stats import stationary_bootstrap_ci


def _sample_mean(x: NDArray[np.float64]) -> float:
    return float(np.mean(x))


def _ar1_series(n: int, phi: float, mean: float, rng: np.random.Generator) -> NDArray[np.float64]:
    """Generate a stationary Gaussian AR(1) series with unit innovation variance."""
    eps: NDArray[np.float64] = rng.standard_normal(n)
    x: NDArray[np.float64] = np.empty(n, dtype=np.float64)
    x[0] = mean + eps[0] / math.sqrt(1.0 - phi * phi)
    for t in range(1, n):
        x[t] = mean + phi * (x[t - 1] - mean) + eps[t]
    return x


class TestStationaryBootstrap:
    """Reproducibility, behavior, validation, and slow coverage tests."""

    def test_same_seed_reproducibility(self) -> None:
        rng = np.random.default_rng(101)
        x: NDArray[np.float64] = rng.standard_normal(150)
        ci_a = stationary_bootstrap_ci(x, _sample_mean, mean_block=5.0, b=500, alpha=0.05, seed=77)
        ci_b = stationary_bootstrap_ci(x, _sample_mean, mean_block=5.0, b=500, alpha=0.05, seed=77)
        assert ci_a == ci_b
        assert ci_a[0] < _sample_mean(x) < ci_a[1]

        ci_c = stationary_bootstrap_ci(x, _sample_mean, mean_block=5.0, b=500, alpha=0.05, seed=78)
        assert ci_a != ci_c

    def test_iid_case_and_block_widening_on_ar1(self) -> None:
        rng = np.random.default_rng(2024)
        ar1 = _ar1_series(n=400, phi=0.7, mean=0.0, rng=rng)
        lo_iid, hi_iid = stationary_bootstrap_ci(
            ar1, _sample_mean, mean_block=1.0, b=1000, alpha=0.05, seed=11
        )
        lo_blk, hi_blk = stationary_bootstrap_ci(
            ar1, _sample_mean, mean_block=12.0, b=1000, alpha=0.05, seed=11
        )
        assert (hi_blk - lo_blk) > (hi_iid - lo_iid)

    def test_invalid_inputs_raise_value_error(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

        with pytest.raises(ValueError, match="1D"):
            stationary_bootstrap_ci(np.ones((2, 2), dtype=np.float64), _sample_mean, mean_block=2.0)
        with pytest.raises(ValueError, match="at least 2"):
            stationary_bootstrap_ci([1.0], _sample_mean, mean_block=2.0)
        with pytest.raises(ValueError, match="finite"):
            stationary_bootstrap_ci([1.0, float("nan"), 3.0], _sample_mean, mean_block=2.0)
        with pytest.raises(ValueError, match="mean_block"):
            stationary_bootstrap_ci(x, _sample_mean, mean_block=0.5)
        with pytest.raises(ValueError, match="mean_block"):
            stationary_bootstrap_ci(x, _sample_mean, mean_block=float("inf"))
        with pytest.raises(ValueError, match="b must be"):
            stationary_bootstrap_ci(x, _sample_mean, mean_block=2.0, b=0)
        with pytest.raises(ValueError, match="b must be"):
            stationary_bootstrap_ci(x, _sample_mean, mean_block=2.0, b=True)
        with pytest.raises(ValueError, match="alpha"):
            stationary_bootstrap_ci(x, _sample_mean, mean_block=2.0, alpha=0.0)
        with pytest.raises(ValueError, match="alpha"):
            stationary_bootstrap_ci(x, _sample_mean, mean_block=2.0, alpha=1.0)
        with pytest.raises(ValueError, match="non-finite"):
            stationary_bootstrap_ci(x, lambda _arr: float("nan"), mean_block=2.0, b=10, seed=0)

    @pytest.mark.slow
    def test_ar1_95_ci_coverage_200_series(self) -> None:
        """On 200 seeded AR(1) series with known mean, 95% CI covers in [88%, 99%]."""
        rng = np.random.default_rng(202501)
        true_mean = 0.25
        n_series = 200
        covered = 0
        for i in range(n_series):
            series = _ar1_series(n=300, phi=0.4, mean=true_mean, rng=rng)
            lo, hi = stationary_bootstrap_ci(
                series,
                _sample_mean,
                mean_block=12.0,
                b=1000,
                alpha=0.05,
                seed=10_000 + i,
            )
            if lo <= true_mean <= hi:
                covered += 1
        coverage = covered / n_series
        assert 0.88 <= coverage <= 0.99
