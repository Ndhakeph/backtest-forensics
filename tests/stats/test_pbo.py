"""Tests for Combinatorially Symmetric Cross-Validation (CSCV) PBO."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from numpy.typing import NDArray

from btforensics.stats import PBOResult, pbo_cscv


class TestPBOCSCV:
    """Behavioral, tie-handling, and input-validation tests for pbo_cscv."""

    def test_dominant_strategy_gives_zero_pbo(self) -> None:
        rng = np.random.default_rng(123)
        t_obs, n_strat, s_blocks = 120, 6, 6
        perf: NDArray[np.float64] = rng.normal(loc=0.0, scale=0.01, size=(t_obs, n_strat))
        # Strategy 0 has huge positive drift in every single block.
        perf[:, 0] = rng.normal(loc=0.10, scale=0.01, size=t_obs)

        result = pbo_cscv(perf, s=s_blocks)
        assert isinstance(result, PBOResult)
        assert result.n_combinations == math.comb(s_blocks, s_blocks // 2)
        assert result.lambdas.shape == (result.n_combinations,)
        assert result.omegas.shape == (result.n_combinations,)
        assert result.pbo == 0.0
        assert np.allclose(result.omegas, n_strat / (n_strat + 1))
        assert np.allclose(result.lambdas, math.log(n_strat))

    def test_pure_noise_pbo_near_half(self) -> None:
        rng = np.random.default_rng(42)
        perf: NDArray[np.float64] = rng.standard_normal((200, 60))
        result = pbo_cscv(perf, s=10)
        assert result.n_combinations == math.comb(10, 5)
        assert 0.3 <= result.pbo <= 0.7

    def test_ties_handled_by_average_rank(self) -> None:
        rng = np.random.default_rng(99)
        base: NDArray[np.float64] = rng.standard_normal(40)
        # All 4 strategies are identical: OOS average rank is 2.5, omega = 2.5 / 5 = 0.5.
        perf: NDArray[np.float64] = np.column_stack([base, base, base, base])
        result = pbo_cscv(perf, s=4)
        assert result.n_combinations == math.comb(4, 2)
        assert np.allclose(result.omegas, 0.5)
        assert np.allclose(result.lambdas, 0.0)
        assert result.pbo == 1.0

    def test_partial_oos_tie_average_rank(self) -> None:
        rng = np.random.default_rng(7)
        # 4 blocks of 10 rows, 3 strategies:
        # col 0 and col 1 are identical and clearly dominate col 2 in every block.
        # In every split, IS winner is col 0 (lowest index tie-break), OOS ranks for
        # (col 0, col 1, col 2) are (2.5, 2.5, 1.0), so omega = 2.5 / 4 = 0.625.
        strong = rng.normal(loc=0.10, scale=0.01, size=40)
        weak = rng.normal(loc=-0.10, scale=0.01, size=40)
        perf: NDArray[np.float64] = np.column_stack([strong, strong, weak])
        result = pbo_cscv(perf, s=4)
        expected_omega = 2.5 / 4.0
        expected_lambda = math.log(expected_omega / (1.0 - expected_omega))
        assert np.allclose(result.omegas, expected_omega)
        assert np.allclose(result.lambdas, expected_lambda)
        assert result.pbo == 0.0

    def test_invalid_inputs_raise_value_error(self) -> None:
        rng = np.random.default_rng(0)
        valid: NDArray[np.float64] = rng.standard_normal((20, 4))

        with pytest.raises(ValueError, match="2D"):
            pbo_cscv(rng.standard_normal(20), s=4)
        with pytest.raises(ValueError, match="at least 2 observations"):
            pbo_cscv(rng.standard_normal((1, 4)), s=2)
        with pytest.raises(ValueError, match="at least 2 strategies"):
            pbo_cscv(rng.standard_normal((20, 1)), s=4)
        with pytest.raises(ValueError, match="even integer"):
            pbo_cscv(valid, s=5)
        with pytest.raises(ValueError, match="even integer"):
            pbo_cscv(valid, s=0)
        with pytest.raises(ValueError, match="even integer"):
            pbo_cscv(valid, s=True)
        with pytest.raises(ValueError, match="evenly divide"):
            pbo_cscv(valid, s=6)
        with pytest.raises(ValueError, match="train/test split"):
            pbo_cscv(rng.standard_normal((2, 3)), s=2)

        bad_nan = valid.copy()
        bad_nan[0, 0] = float("nan")
        with pytest.raises(ValueError, match="finite"):
            pbo_cscv(bad_nan, s=4)

    def test_zero_variance_column_gets_zero_sharpe(self) -> None:
        idx = np.arange(40)
        even = idx % 2 == 0
        perf: NDArray[np.float64] = np.column_stack(
            [
                np.where(even, 0.02, -0.01),
                np.full(40, 0.01),
                np.where(even, 0.01, -0.02),
            ]
        )
        res = pbo_cscv(perf, s=4)
        assert res.pbo == 0.0
        assert np.allclose(res.omegas, 3.0 / 4.0)


def _naive_pbo(perf: NDArray[np.float64], s: int) -> NDArray[np.float64]:
    """CSCV written literally from the paper: concatenate rows, Sharpe, rank, logit."""
    blocks = np.split(perf, s)
    n = perf.shape[1]
    lambdas = []
    for combo in itertools.combinations(range(s), s // 2):
        train = np.vstack([blocks[i] for i in combo])
        test = np.vstack([blocks[i] for i in range(s) if i not in combo])
        sr_is = train.mean(axis=0) / train.std(axis=0, ddof=1)
        sr_oos = test.mean(axis=0) / test.std(axis=0, ddof=1)
        best = int(np.argmax(sr_is))
        rank = float((sr_oos < sr_oos[best]).sum()) + ((sr_oos == sr_oos[best]).sum() + 1) / 2
        omega = rank / (n + 1)
        lambdas.append(math.log(omega / (1 - omega)))
    return np.asarray(lambdas, dtype=np.float64)


@pytest.mark.parametrize(("s", "n"), [(8, 5), (10, 20), (16, 3)])
def test_pooled_block_sums_equal_literal_concatenation(s: int, n: int) -> None:
    rng = np.random.default_rng(7)
    perf = rng.normal(0.0005, 0.01, (s * 25, n)) + rng.normal(0, 0.002, (s * 25, 1))
    result = pbo_cscv(perf, s)
    np.testing.assert_allclose(result.lambdas, _naive_pbo(perf, s), rtol=0, atol=1e-12)
