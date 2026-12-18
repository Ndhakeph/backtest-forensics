"""Sharpe ratio, autocorrelation adjustment, PSR, MinTRL, DSR, and effective trial counts."""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "DSRSensitivityRow",
    "dsr",
    "dsr_sensitivity",
    "expected_max_sr",
    "lo_adjusted_sharpe",
    "lo_eta",
    "min_trl",
    "n_eff_equicorrelation",
    "n_eff_participation",
    "psr",
    "sharpe",
]

_EULER_MASCHERONI: float = 0.5772156649015329
_STD_NORMAL: NormalDist = NormalDist(0.0, 1.0)


class DSRSensitivityRow(NamedTuple):
    """One row of the Deflated Sharpe Ratio sensitivity grid.

    Attributes:
        n_trials_label: Label for the trial count definition
            (``"declared"``, ``"participation"``, or ``"equicorrelation"``).
        n_trials: Effective or declared number of trials (dimensionless count).
        v_multiplier: Multiplier applied to the trial SR variance (dimensionless).
        dsr: Deflated Sharpe Ratio probability in ``[0, 1]`` (dimensionless).
    """

    n_trials_label: str
    n_trials: float
    v_multiplier: float
    dsr: float


def _as_1d_returns(returns: NDArray[np.float64] | Sequence[float]) -> NDArray[np.float64]:
    """Validate and convert a 1D return series to a finite float64 array."""
    arr: NDArray[np.float64] = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"returns must be 1D, got shape {arr.shape}")
    if arr.size < 2:
        raise ValueError(f"returns requires at least 2 observations, got {arr.size}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("returns must contain only finite values")
    return arr


def _as_correlation_matrix(
    corr: NDArray[np.float64] | Sequence[Sequence[float]],
) -> NDArray[np.float64]:
    """Validate and convert a 2D correlation matrix to a finite symmetric float64 array."""
    mat: NDArray[np.float64] = np.asarray(corr, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"corr must be a square 2D matrix, got shape {mat.shape}")
    if mat.shape[0] < 1:
        raise ValueError("corr must have at least 1 row and column")
    if not bool(np.all(np.isfinite(mat))):
        raise ValueError("corr must contain only finite values")
    if not bool(np.allclose(mat, mat.T, atol=1e-8)):
        raise ValueError("corr must be symmetric")
    if not bool(np.allclose(np.diag(mat), 1.0, atol=1e-6)):
        raise ValueError("corr diagonal entries must equal 1")
    if float(np.min(mat)) < -1.0 - 1e-8 or float(np.max(mat)) > 1.0 + 1e-8:
        raise ValueError("corr entries must lie in [-1, 1]")
    sym: NDArray[np.float64] = 0.5 * (mat + mat.T)
    return sym


def _psr_denom_sq(sr: float, skew: float, kurt: float) -> float:
    """Compute the squared denominator of the PSR z-statistic and validate positivity."""
    if not (math.isfinite(sr) and math.isfinite(skew) and math.isfinite(kurt)):
        raise ValueError("sr, skew, and kurt must be finite")
    denom_sq = 1.0 - skew * sr + 0.25 * (kurt - 1.0) * (sr * sr)
    if denom_sq <= 0.0:
        raise ValueError(
            "PSR variance factor 1 - skew*sr + ((kurt - 1)/4)*sr^2 must be positive, "
            f"got {denom_sq}"
        )
    return denom_sq


def sharpe(
    returns: NDArray[np.float64] | Sequence[float],
    periods_per_year: float = 252.0,
) -> float:
    """Compute the annualised sample Sharpe ratio (excess return over sample std).

    Reference:
        Sharpe, W. F. (1994). The Sharpe Ratio. Journal of Portfolio Management,
        21(1), 49-58.

    Args:
        returns: Excess return series in per-period return units (dimensionless ratio
            per observation period). Requires at least 2 finite observations with
            non-zero sample standard deviation.
        periods_per_year: Number of observation periods per year (periods / year, > 0).
            Pass ``1.0`` to obtain the non-annualised per-period Sharpe ratio.

    Returns:
        Annualised Sharpe ratio in units of ``1 / sqrt(year)`` (dimensionless per
        period when ``periods_per_year == 1.0``).

    Raises:
        ValueError: If fewer than 2 observations are given, inputs are non-finite,
            ``periods_per_year <= 0``, or sample variance is zero.
    """
    arr = _as_1d_returns(returns)
    if not math.isfinite(periods_per_year) or periods_per_year <= 0.0:
        raise ValueError(f"periods_per_year must be positive and finite, got {periods_per_year}")
    std = float(np.std(arr, ddof=1))
    # A constant series can leave a rounding residue (about 1e-18), not an exact zero.
    if std <= 1e-12 * max(1.0, float(np.max(np.abs(arr)))):
        raise ValueError("returns has zero variance")
    mean = float(np.mean(arr))
    return (mean / std) * math.sqrt(periods_per_year)


def lo_eta(
    q: int,
    autocorrs: NDArray[np.float64] | Sequence[float],
) -> float:
    """Compute Lo's serial-correlation time-aggregation multiplier ``eta(q)``.

    Reference:
        Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal,
        58(4), 36-52.

    Args:
        q: Aggregation horizon in number of periods (integer count >= 1, e.g. 12 for
            monthly-to-annual aggregation).
        autocorrs: Autocorrelations ``[rho_1, ..., rho_{q-1}]`` at lags ``1`` through
            ``q - 1`` (dimensionless). Must have length ``q - 1``.

    Returns:
        Time-aggregation scaling factor ``eta(q)`` (dimensionless multiplier applied to
        a per-period Sharpe ratio to obtain a ``q``-period Sharpe ratio). Reduces to
        ``sqrt(q)`` when all autocorrelations are zero.

    Raises:
        ValueError: If ``q < 1``, ``len(autocorrs) != q - 1``, any autocorrelation is
            non-finite, or the denominator ``q + 2 * sum((q - k) * rho_k) <= 0``.
    """
    if isinstance(q, bool) or q < 1:
        raise ValueError(f"q must be an integer >= 1, got {q}")
    ac: NDArray[np.float64] = np.asarray(autocorrs, dtype=np.float64)
    if ac.ndim != 1 or ac.size != q - 1:
        raise ValueError(f"autocorrs must be 1D of length q - 1 ({q - 1}), got shape {ac.shape}")
    if not bool(np.all(np.isfinite(ac))):
        raise ValueError("autocorrs must contain only finite values")
    if q == 1:
        return 1.0
    weights: NDArray[np.float64] = np.arange(q - 1, 0, -1, dtype=np.float64)
    denom = float(q) + 2.0 * float(np.dot(weights, ac))
    if denom <= 0.0:
        raise ValueError(f"Lo eta(q) variance denominator must be positive, got {denom}")
    return float(q) / math.sqrt(denom)


def lo_adjusted_sharpe(
    returns: NDArray[np.float64] | Sequence[float],
    q: int,
) -> float:
    """Compute Lo's serial-correlation-adjusted ``q``-period Sharpe ratio.

    Computes sample autocorrelations ``rho_k`` for ``k = 1, ..., q - 1`` as
    ``sum((r_t - r_bar)(r_{t-k} - r_bar)) / sum((r_t - r_bar)^2)`` and scales the
    per-period sample Sharpe ratio by :func:`lo_eta`.

    Reference:
        Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal,
        58(4), 36-52.

    Args:
        returns: Excess return series in per-period return units (dimensionless ratio
            per observation period). Requires at least ``max(2, q)`` observations and
            non-zero sample variance.
        q: Aggregation horizon in number of periods (integer count >= 1, e.g. 12 for
            monthly-to-annual).

    Returns:
        Serial-correlation-adjusted ``q``-period Sharpe ratio (dimensionless over the
        ``q``-period horizon; annualised when ``q`` is periods per year).

    Raises:
        ValueError: If ``q < 1``, fewer than ``max(2, q)`` observations are provided,
            inputs are non-finite, or variance is zero.
    """
    if isinstance(q, bool) or q < 1:
        raise ValueError(f"q must be an integer >= 1, got {q}")
    arr = _as_1d_returns(returns)
    if arr.size < q:
        raise ValueError(f"returns length ({arr.size}) must be at least q ({q})")
    sr_per_period = sharpe(arr, periods_per_year=1.0)
    if q == 1:
        return sr_per_period
    centered: NDArray[np.float64] = arr - float(np.mean(arr))
    ss = float(np.dot(centered, centered))
    autocorrs: NDArray[np.float64] = np.empty(q - 1, dtype=np.float64)
    for lag in range(1, q):
        autocorrs[lag - 1] = float(np.dot(centered[lag:], centered[:-lag])) / ss
    return lo_eta(q, autocorrs) * sr_per_period


def psr(
    sr: float,
    sr_star: float,
    n: int,
    skew: float,
    kurt: float,
) -> float:
    """Compute the Probabilistic Sharpe Ratio (PSR) against a benchmark Sharpe ratio.

    Reference:
        Bailey, D. H., & Lopez de Prado, M. (2012). The Sharpe Ratio Efficient
        Frontier. Journal of Risk, 15(2), 3-44.

    Args:
        sr: Observed non-annualised per-period Sharpe ratio (dimensionless per period).
        sr_star: Benchmark non-annualised per-period Sharpe ratio (dimensionless per
            period).
        n: Number of return observations (integer count >= 2).
        skew: Sample skewness of per-period returns (dimensionless; 0 for normal).
        kurt: Sample raw (non-excess) kurtosis of per-period returns (dimensionless;
            3 for normal).

    Returns:
        Probability in ``[0, 1]`` (dimensionless) that the true per-period Sharpe ratio
        exceeds ``sr_star``.

    Raises:
        ValueError: If ``n < 2``, any argument is non-finite, or the PSR variance
            factor ``1 - skew * sr + ((kurt - 1) / 4) * sr^2 <= 0``.
    """
    if isinstance(n, bool) or n < 2:
        raise ValueError(f"n must be an integer >= 2, got {n}")
    if not math.isfinite(sr_star):
        raise ValueError(f"sr_star must be finite, got {sr_star}")
    denom_sq = _psr_denom_sq(sr, skew, kurt)
    z = (sr - sr_star) * math.sqrt(float(n - 1)) / math.sqrt(denom_sq)
    return _STD_NORMAL.cdf(z)


def min_trl(
    sr: float,
    sr_star: float,
    skew: float,
    kurt: float,
    alpha: float = 0.05,
) -> float:
    """Compute the Minimum Track Record Length (MinTRL) in observation periods.

    Reference:
        Bailey, D. H., & Lopez de Prado, M. (2012). The Sharpe Ratio Efficient
        Frontier. Journal of Risk, 15(2), 3-44.

    Args:
        sr: Observed non-annualised per-period Sharpe ratio (dimensionless per period).
            Must strictly exceed ``sr_star``.
        sr_star: Benchmark non-annualised per-period Sharpe ratio (dimensionless per
            period).
        skew: Sample skewness of per-period returns (dimensionless; 0 for normal).
        kurt: Sample raw (non-excess) kurtosis of per-period returns (dimensionless;
            3 for normal).
        alpha: One-sided significance level in ``(0, 0.5)`` (dimensionless), so the
            required confidence level is ``1 - alpha`` (default 0.05 for 95%).

    Returns:
        Minimum required track record length in observation periods (count of periods;
        divide by ``periods_per_year`` to convert to years).

    Raises:
        ValueError: If ``sr <= sr_star``, ``alpha`` is not in ``(0, 0.5)``, any input
            is non-finite, or the PSR variance factor is non-positive.
    """
    if not (math.isfinite(sr_star) and math.isfinite(alpha)):
        raise ValueError("sr_star and alpha must be finite")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    denom_sq = _psr_denom_sq(sr, skew, kurt)
    if sr <= sr_star:
        raise ValueError(f"sr ({sr}) must be strictly greater than sr_star ({sr_star})")
    z_crit = _STD_NORMAL.inv_cdf(1.0 - alpha)
    return 1.0 + denom_sq * ((z_crit / (sr - sr_star)) ** 2)


def expected_max_sr(n_trials: float, var_sr: float) -> float:
    """Compute the expected maximum Sharpe ratio across ``n_trials`` zero-mean trials.

    Uses the False Strategy theorem approximation:
    ``sqrt(var_sr) * ((1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N * e)))``,
    with ``gamma`` the Euler-Mascheroni constant, returning ``0.0`` when ``N == 1``.

    Reference:
        Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio:
        Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.
        Journal of Portfolio Management, 40(5), 94-107.

    Args:
        n_trials: Number of independent (or effective) trials ``N`` (dimensionless
            count, ``>= 1``).
        var_sr: Cross-sectional variance of trial Sharpe ratios ``V`` (squared SR
            units, ``>= 0``). Output shares the square-root units of ``var_sr`` (e.g.
            annualised SR if ``var_sr`` is variance of annualised trial SRs).

    Returns:
        Expected maximum trial Sharpe ratio in the same units as ``sqrt(var_sr)``.

    Raises:
        ValueError: If ``n_trials < 1``, ``var_sr < 0``, or either input is non-finite.
    """
    if not (math.isfinite(n_trials) and math.isfinite(var_sr)):
        raise ValueError("n_trials and var_sr must be finite")
    if n_trials < 1.0:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if var_sr < 0.0:
        raise ValueError(f"var_sr must be >= 0, got {var_sr}")
    if n_trials == 1.0 or var_sr == 0.0:
        return 0.0
    z1 = _STD_NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
    z2 = _STD_NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    e_max = (1.0 - _EULER_MASCHERONI) * z1 + _EULER_MASCHERONI * z2
    return math.sqrt(var_sr) * max(0.0, e_max)


def dsr(
    sr_annual: float,
    n: int,
    skew: float,
    kurt: float,
    n_trials: float,
    var_sr_annual: float,
    periods_per_year: float = 252.0,
) -> float:
    """Compute the Deflated Sharpe Ratio (DSR) correcting for selection bias.

    Computes the benchmark expected maximum annualised Sharpe ratio
    ``sr0_annual = expected_max_sr(n_trials, var_sr_annual)``, de-annualises both
    ``sr_annual`` and ``sr0_annual`` by ``sqrt(periods_per_year)``, and evaluates
    :func:`psr` in per-period units.

    Reference:
        Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio:
        Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.
        Journal of Portfolio Management, 40(5), 94-107.

    Args:
        sr_annual: Observed annualised Sharpe ratio in ``1 / sqrt(year)`` units
            (pass ``periods_per_year=1.0`` for per-period inputs).
        n: Number of return observations (integer count >= 2).
        skew: Sample skewness of per-period returns (dimensionless; 0 for normal).
        kurt: Sample raw (non-excess) kurtosis of per-period returns (dimensionless;
            3 for normal).
        n_trials: Number of independent (or effective) trials ``N`` (dimensionless
            count, ``>= 1``). When ``n_trials == 1``, DSR reduces to PSR against 0.
        var_sr_annual: Cross-sectional variance of annualised trial Sharpe ratios
            (in ``1 / year`` units, ``>= 0``).
        periods_per_year: Observation frequency in periods per year (``> 0``).

    Returns:
        Deflated Sharpe Ratio probability in ``[0, 1]`` (dimensionless).

    Raises:
        ValueError: If any parameter violates domain constraints (``n < 2``,
            ``n_trials < 1``, ``var_sr_annual < 0``, ``periods_per_year <= 0``,
            non-finite inputs, or non-positive PSR denominator).
    """
    if not math.isfinite(periods_per_year) or periods_per_year <= 0.0:
        raise ValueError(f"periods_per_year must be positive and finite, got {periods_per_year}")
    if not math.isfinite(sr_annual):
        raise ValueError(f"sr_annual must be finite, got {sr_annual}")
    sr0_annual = expected_max_sr(n_trials, var_sr_annual)
    scale = math.sqrt(periods_per_year)
    return psr(sr_annual / scale, sr0_annual / scale, n, skew, kurt)


def n_eff_participation(
    corr: NDArray[np.float64] | Sequence[Sequence[float]],
) -> float:
    """Compute the eigenvalue participation-ratio effective number of trials.

    Defined as ``(sum(lambda_i))^2 / sum(lambda_i^2)`` over the eigenvalues
    ``lambda_i`` of the trial return correlation matrix.

    Reference:
        Bretherton, C. S., Widmann, M., Dymnikov, V. P., Wallace, J. M., & Blade, I.
        (1999). The Effective Number of Spatial Degrees of Freedom of a Time-Varying
        Field. Journal of Climate, 12(7), 1990-2009; Meucci, A. (2009). Managing
        Diversification. Risk, 22(5), 74-79.

    Args:
        corr: Symmetric positive semi-definite ``N x N`` correlation matrix
            (dimensionless entries in ``[-1, 1]`` with unit diagonal).

    Returns:
        Effective number of independent trials in ``[1, N]`` (dimensionless count).

    Raises:
        ValueError: If ``corr`` is not a valid positive semi-definite correlation
            matrix.
    """
    sym = _as_correlation_matrix(corr)
    eigvals: NDArray[np.float64] = np.asarray(np.linalg.eigvalsh(sym), dtype=np.float64)
    if float(np.min(eigvals)) < -1e-8:
        raise ValueError("corr must be positive semi-definite")
    clipped: NDArray[np.float64] = np.maximum(eigvals, 0.0)
    sum_l = float(np.sum(clipped))
    sum_l2 = float(np.dot(clipped, clipped))
    return (sum_l * sum_l) / sum_l2


def n_eff_equicorrelation(
    corr: NDArray[np.float64] | Sequence[Sequence[float]],
) -> float:
    """Implied number of independent trials from the average correlation.

    Defined as ``rho_bar + (1 - rho_bar) * M`` clipped to ``[1, M]``, where ``rho_bar``
    is the equal-weighted mean of the ``M * (M - 1)`` off-diagonal entries of ``corr``:
    a linear interpolation between M independent trials (rho_bar = 0) and a single trial
    (rho_bar = 1). This is NOT the effective sample size of an average,
    ``M / (1 + (M - 1) * rho_bar)``, which measures something else and is much smaller.

    Reference:
        Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio:
        Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.
        Journal of Portfolio Management, 40(5), 94-107; Appendix A.3, Eq. (8) for the
        equal-weighted average correlation and Eq. (9) for this interpolation.

    Args:
        corr: Symmetric ``N x N`` correlation matrix (dimensionless entries in
            ``[-1, 1]`` with unit diagonal).

    Returns:
        Effective number of independent trials clipped to ``[1, N]`` (dimensionless
        count).

    Raises:
        ValueError: If ``corr`` is not a valid symmetric correlation matrix.
    """
    sym = _as_correlation_matrix(corr)
    n = sym.shape[0]
    if n == 1:
        return 1.0
    off_diag_sum = float(np.sum(sym) - np.trace(sym))
    rho_bar = off_diag_sum / float(n * (n - 1))
    raw = rho_bar + (1.0 - rho_bar) * float(n)
    return min(float(n), max(1.0, raw))


def dsr_sensitivity(
    sr_annual: float,
    n: int,
    skew: float,
    kurt: float,
    n_trials_declared: float,
    var_sr_annual: float,
    corr: NDArray[np.float64] | Sequence[Sequence[float]],
    periods_per_year: float = 252.0,
    v_multipliers: Sequence[float] = (0.5, 1.0, 2.0),
) -> list[DSRSensitivityRow]:
    """Evaluate a DSR sensitivity grid over trial-count estimators and SR variances.

    Evaluates :func:`dsr` across ``N`` in ``{declared, participation, equicorrelation}``
    and ``var_sr_annual * multiplier`` for each multiplier in ``v_multipliers``
    (default ``(0.5, 1.0, 2.0)``).

    Reference:
        Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio:
        Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.
        Journal of Portfolio Management, 40(5), 94-107.

    Args:
        sr_annual: Observed annualised Sharpe ratio in ``1 / sqrt(year)`` units.
        n: Number of return observations (integer count >= 2).
        skew: Sample skewness of per-period returns (dimensionless).
        kurt: Sample raw (non-excess) kurtosis of per-period returns (dimensionless).
        n_trials_declared: Declared number of trials ``N`` (dimensionless count >= 1).
        var_sr_annual: Baseline cross-sectional variance of annualised trial Sharpe
            ratios (in ``1 / year`` units, ``>= 0``).
        corr: Symmetric positive semi-definite ``K x K`` trial correlation matrix
            (dimensionless entries in ``[-1, 1]``).
        periods_per_year: Observation frequency in periods per year (``> 0``).
        v_multipliers: Sequence of non-negative dimensionless multipliers applied to
            ``var_sr_annual``.

    Returns:
        List of :class:`DSRSensitivityRow` named tuples
        ``(n_trials_label, n_trials, v_multiplier, dsr)`` with ``dsr`` in ``[0, 1]``.

    Raises:
        ValueError: If any multiplier is negative or non-finite, or if any underlying
            correlation or DSR parameter is invalid.
    """
    n_grid: list[tuple[str, float]] = [
        ("declared", float(n_trials_declared)),
        ("participation", n_eff_participation(corr)),
        ("equicorrelation", n_eff_equicorrelation(corr)),
    ]
    rows: list[DSRSensitivityRow] = []
    for label, n_eff in n_grid:
        for mult in v_multipliers:
            if not math.isfinite(mult) or mult < 0.0:
                raise ValueError(f"v_multiplier must be finite and >= 0, got {mult}")
            val = dsr(
                sr_annual=sr_annual,
                n=n,
                skew=skew,
                kurt=kurt,
                n_trials=n_eff,
                var_sr_annual=var_sr_annual * mult,
                periods_per_year=periods_per_year,
            )
            rows.append(
                DSRSensitivityRow(
                    n_trials_label=label,
                    n_trials=n_eff,
                    v_multiplier=float(mult),
                    dsr=val,
                )
            )
    return rows
