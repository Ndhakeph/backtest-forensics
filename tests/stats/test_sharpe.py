"""Tests for Sharpe, Lo adjustment, PSR, MinTRL, DSR, and effective trial counts."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pytest
from numpy.typing import NDArray

from btforensics.stats import (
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


def _ar1_series(n: int, phi: float, mean: float, seed: int) -> NDArray[np.float64]:
    """Generate a stationary Gaussian AR(1) series with known mean and AR coefficient."""
    rng = np.random.default_rng(seed)
    eps: NDArray[np.float64] = rng.standard_normal(n)
    x: NDArray[np.float64] = np.empty(n, dtype=np.float64)
    x[0] = mean + eps[0] / math.sqrt(1.0 - phi * phi)
    for t in range(1, n):
        x[t] = mean + phi * (x[t - 1] - mean) + eps[t]
    return x


class TestVerifiedPaperReferences:
    """Assertions against primary-source worked examples from the spec."""

    @pytest.mark.parametrize(
        ("periods_per_year", "expected_years"),
        [
            (252, 2.73),
            (52, 2.83),
            (12, 3.24),
        ],
    )
    def test_min_trl_bailey_lopez_de_prado_2012(
        self, periods_per_year: int, expected_years: float
    ) -> None:
        """MinTRL reference values: Bailey & Lopez de Prado (2012), J. Risk 15(2)."""
        scale = math.sqrt(float(periods_per_year))
        n_periods = min_trl(
            sr=2.0 / scale,
            sr_star=1.0 / scale,
            skew=0.0,
            kurt=3.0,
            alpha=0.05,
        )
        years = n_periods / float(periods_per_year)
        assert round(years, 2) == expected_years
        assert years == pytest.approx(expected_years, abs=0.005)

    @pytest.mark.parametrize(
        ("n_trials", "expected_sr0_annual", "expected_dsr"),
        [
            (100, 1.7894, 0.9004),
            (46, 1.5869, 0.9505),
        ],
    )
    def test_dsr_bailey_lopez_de_prado_2014(
        self,
        n_trials: int,
        expected_sr0_annual: float,
        expected_dsr: float,
    ) -> None:
        """DSR and SR0 reference values: Bailey & Lopez de Prado (2014), JPM 40(5)."""
        sr0_annual = expected_max_sr(n_trials=n_trials, var_sr=0.5)
        assert round(sr0_annual, 4) == expected_sr0_annual
        assert sr0_annual == pytest.approx(expected_sr0_annual, abs=5e-5)

        val = dsr(
            sr_annual=2.5,
            n=1250,
            skew=-3.0,
            kurt=10.0,
            n_trials=n_trials,
            var_sr_annual=0.5,
            periods_per_year=250.0,
        )
        assert round(val, 4) == expected_dsr
        assert val == pytest.approx(expected_dsr, abs=5e-5)

    @pytest.mark.parametrize(
        ("rho", "expected_eta"),
        [
            (-0.2, 4.17),
            (0.0, 3.46),
            (0.2, 2.88),
        ],
    )
    def test_lo_eta_2002_ar1_q12(self, rho: float, expected_eta: float) -> None:
        """Lo (2002), FAJ 58(4), eta(12) for AR(1) with rho_k = rho^k."""
        autocorrs = [rho**k for k in range(1, 12)]
        eta = lo_eta(12, autocorrs)
        assert round(eta, 2) == expected_eta
        assert eta == pytest.approx(expected_eta, abs=0.005)


class TestClosedFormSpecialCases:
    """Closed-form identities specified in the task."""

    def test_psr_at_sr_equals_sr_star_is_half(self) -> None:
        for sr_val, skew, kurt in [(0.0, 0.0, 3.0), (0.15, -1.2, 6.0), (-0.1, 0.5, 4.5)]:
            val = psr(sr_val, sr_val, n=250, skew=skew, kurt=kurt)
            assert val == pytest.approx(0.5, abs=1e-12)

    def test_psr_normal_returns_kurtosis_three_denominator(self) -> None:
        sr_val = 0.2
        sr_star = 0.05
        n = 100
        expected_z = (sr_val - sr_star) * math.sqrt(n - 1) / math.sqrt(1.0 + 0.5 * sr_val * sr_val)
        expected_psr = NormalDist(0.0, 1.0).cdf(expected_z)
        assert psr(sr_val, sr_star, n=n, skew=0.0, kurt=3.0) == pytest.approx(
            expected_psr, rel=1e-12
        )

    def test_dsr_with_n_trials_one_equals_psr_against_zero(self) -> None:
        sr_ann = 1.8
        periods = 252.0
        n = 500
        skew = -0.4
        kurt = 4.2
        dsr_val = dsr(
            sr_annual=sr_ann,
            n=n,
            skew=skew,
            kurt=kurt,
            n_trials=1,
            var_sr_annual=0.75,
            periods_per_year=periods,
        )
        psr_val = psr(sr_ann / math.sqrt(periods), 0.0, n=n, skew=skew, kurt=kurt)
        assert dsr_val == pytest.approx(psr_val, rel=1e-12)

    def test_expected_max_sr_zero_cases(self) -> None:
        assert expected_max_sr(1, 0.5) == 0.0
        assert expected_max_sr(50, 0.0) == 0.0

    @pytest.mark.parametrize("dim", [1, 2, 5, 10])
    def test_n_eff_identity_and_all_ones(self, dim: int) -> None:
        eye: NDArray[np.float64] = np.eye(dim, dtype=np.float64)
        ones: NDArray[np.float64] = np.ones((dim, dim), dtype=np.float64)
        assert n_eff_participation(eye) == pytest.approx(float(dim), rel=1e-12)
        assert n_eff_participation(ones) == pytest.approx(1.0, rel=1e-12)
        assert n_eff_equicorrelation(eye) == pytest.approx(float(dim), rel=1e-12)
        assert n_eff_equicorrelation(ones) == pytest.approx(1.0, rel=1e-12)

    def test_n_eff_equicorrelation_closed_form_and_clipping(self) -> None:
        rho = 0.5
        n = 5
        mat: NDArray[np.float64] = np.full((n, n), rho, dtype=np.float64)
        np.fill_diagonal(mat, 1.0)
        # Bailey and Lopez de Prado (2014), Appendix A.3, Eq. 9: N = rho + (1 - rho) * M,
        # interpolating between M independent trials (rho = 0) and one trial (rho = 1).
        assert n_eff_equicorrelation(mat) == pytest.approx(rho + (1.0 - rho) * n, rel=1e-12)
        assert n_eff_equicorrelation(mat) == pytest.approx(3.0, rel=1e-12)

        neg_corr = np.array([[1.0, -0.5], [-0.5, 1.0]], dtype=np.float64)
        assert n_eff_equicorrelation(neg_corr) == pytest.approx(2.0, rel=1e-12)

        perfect_neg = np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
        assert n_eff_equicorrelation(perfect_neg) == pytest.approx(2.0, rel=1e-12)

    def test_sharpe_and_lo_adjusted_sharpe_properties(self) -> None:
        r = np.array([0.01, 0.02, -0.005, 0.015, 0.008], dtype=np.float64)
        expected_sr = (float(np.mean(r)) / float(np.std(r, ddof=1))) * math.sqrt(252.0)
        assert sharpe(r, 252.0) == pytest.approx(expected_sr, rel=1e-12)
        assert lo_eta(1, []) == 1.0
        assert lo_adjusted_sharpe(r, q=1) == pytest.approx(sharpe(r, 1.0), rel=1e-12)

        pos_ar1 = _ar1_series(n=2000, phi=0.4, mean=0.2, seed=7)
        neg_ar1 = _ar1_series(n=2000, phi=-0.4, mean=0.2, seed=8)
        assert lo_adjusted_sharpe(pos_ar1, q=12) < sharpe(pos_ar1, periods_per_year=12.0)
        assert lo_adjusted_sharpe(neg_ar1, q=12) > sharpe(neg_ar1, periods_per_year=12.0)

    def test_dsr_sensitivity_grid_structure_and_values(self) -> None:
        corr = np.array(
            [
                [1.0, 0.4, 0.4, 0.4],
                [0.4, 1.0, 0.4, 0.4],
                [0.4, 0.4, 1.0, 0.4],
                [0.4, 0.4, 0.4, 1.0],
            ],
            dtype=np.float64,
        )
        rows = dsr_sensitivity(
            sr_annual=2.0,
            n=500,
            skew=-0.5,
            kurt=4.0,
            n_trials_declared=10,
            var_sr_annual=0.5,
            corr=corr,
            periods_per_year=252.0,
        )
        assert len(rows) == 9
        assert all(isinstance(row, DSRSensitivityRow) for row in rows)
        labels = [row.n_trials_label for row in rows]
        assert labels == [
            "declared",
            "declared",
            "declared",
            "participation",
            "participation",
            "participation",
            "equicorrelation",
            "equicorrelation",
            "equicorrelation",
        ]
        for row in rows:
            label, n_eff, mult, val = row
            assert label in {"declared", "participation", "equicorrelation"}
            direct = dsr(
                sr_annual=2.0,
                n=500,
                skew=-0.5,
                kurt=4.0,
                n_trials=n_eff,
                var_sr_annual=0.5 * mult,
                periods_per_year=252.0,
            )
            assert val == pytest.approx(direct, rel=1e-12)
        # Higher variance multiplier raises the SR0 hurdle and lowers DSR.
        declared_vals = [r.dsr for r in rows if r.n_trials_label == "declared"]
        assert declared_vals[0] >= declared_vals[1] >= declared_vals[2]


class TestInvalidInputs:
    """ValueError checks across all public functions in sharpe.py."""

    def test_sharpe_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            sharpe([0.01], 252.0)
        with pytest.raises(ValueError, match="1D"):
            sharpe(np.ones((2, 2), dtype=np.float64), 252.0)
        with pytest.raises(ValueError, match="finite"):
            sharpe([0.01, float("nan")], 252.0)
        with pytest.raises(ValueError, match="zero variance"):
            sharpe([0.05, 0.05, 0.05], 252.0)
        with pytest.raises(ValueError, match="periods_per_year"):
            sharpe([0.01, 0.02], 0.0)
        with pytest.raises(ValueError, match="periods_per_year"):
            sharpe([0.01, 0.02], -12.0)

    def test_lo_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="q must be"):
            lo_eta(0, [])
        with pytest.raises(ValueError, match="q must be"):
            lo_eta(True, [])
        with pytest.raises(ValueError, match="length q - 1"):
            lo_eta(4, [0.1, 0.2])
        with pytest.raises(ValueError, match="finite"):
            lo_eta(2, [float("nan")])
        with pytest.raises(ValueError, match="denominator"):
            lo_eta(3, [-0.9, -0.9])

        with pytest.raises(ValueError, match="q must be"):
            lo_adjusted_sharpe([0.01, 0.02], 0)
        with pytest.raises(ValueError, match="at least q"):
            lo_adjusted_sharpe([0.01, 0.02, 0.03], 5)
        with pytest.raises(ValueError, match="zero variance"):
            lo_adjusted_sharpe([0.01, 0.01, 0.01, 0.01], 2)

    def test_psr_and_min_trl_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="n must be"):
            psr(0.1, 0.0, n=1, skew=0.0, kurt=3.0)
        with pytest.raises(ValueError, match="n must be"):
            psr(0.1, 0.0, n=True, skew=0.0, kurt=3.0)
        with pytest.raises(ValueError, match="finite"):
            psr(0.1, float("inf"), n=10, skew=0.0, kurt=3.0)
        with pytest.raises(ValueError, match="finite"):
            psr(float("nan"), 0.0, n=10, skew=0.0, kurt=3.0)
        with pytest.raises(ValueError, match="positive"):
            psr(2.0, 0.0, n=10, skew=10.0, kurt=1.0)

        with pytest.raises(ValueError, match="strictly greater"):
            min_trl(0.1, 0.1, skew=0.0, kurt=3.0)
        with pytest.raises(ValueError, match="strictly greater"):
            min_trl(0.05, 0.1, skew=0.0, kurt=3.0)
        with pytest.raises(ValueError, match="alpha"):
            min_trl(0.2, 0.1, skew=0.0, kurt=3.0, alpha=0.0)
        with pytest.raises(ValueError, match="alpha"):
            min_trl(0.2, 0.1, skew=0.0, kurt=3.0, alpha=0.5)
        with pytest.raises(ValueError, match="finite"):
            min_trl(0.2, float("nan"), skew=0.0, kurt=3.0, alpha=0.05)

    def test_expected_max_sr_and_dsr_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="n_trials"):
            expected_max_sr(0.5, 0.5)
        with pytest.raises(ValueError, match="var_sr"):
            expected_max_sr(10, -0.1)
        with pytest.raises(ValueError, match="finite"):
            expected_max_sr(float("inf"), 0.5)

        with pytest.raises(ValueError, match="periods_per_year"):
            dsr(2.0, 100, 0.0, 3.0, 10, 0.5, periods_per_year=0.0)
        with pytest.raises(ValueError, match="sr_annual"):
            dsr(float("nan"), 100, 0.0, 3.0, 10, 0.5, periods_per_year=252.0)

    def test_correlation_matrix_and_sensitivity_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="square 2D"):
            n_eff_participation(np.ones((2, 3), dtype=np.float64))
        with pytest.raises(ValueError, match="at least 1"):
            n_eff_participation(np.empty((0, 0), dtype=np.float64))
        with pytest.raises(ValueError, match="finite"):
            n_eff_participation(np.array([[1.0, float("nan")], [float("nan"), 1.0]]))
        with pytest.raises(ValueError, match="symmetric"):
            n_eff_participation(np.array([[1.0, 0.5], [0.2, 1.0]]))
        with pytest.raises(ValueError, match="diagonal"):
            n_eff_participation(np.array([[0.9, 0.2], [0.2, 1.0]]))
        with pytest.raises(ValueError, match=r"\[-1, 1\]"):
            n_eff_participation(np.array([[1.0, 1.5], [1.5, 1.0]]))
        non_psd = np.array(
            [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]],
            dtype=np.float64,
        )
        with pytest.raises(ValueError, match="positive semi-definite"):
            n_eff_participation(non_psd)

        with pytest.raises(ValueError, match="v_multiplier"):
            dsr_sensitivity(
                sr_annual=2.0,
                n=200,
                skew=0.0,
                kurt=3.0,
                n_trials_declared=10,
                var_sr_annual=0.5,
                corr=np.eye(3, dtype=np.float64),
                v_multipliers=(-0.5, 1.0),
            )
