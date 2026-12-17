"""Stationary bootstrap confidence intervals for dependent time series."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = ["stationary_bootstrap_ci"]

_TARGET_CHUNK_ELEMENTS: int = 500_000


def stationary_bootstrap_ci(
    x: NDArray[np.float64] | Sequence[float],
    stat: Callable[[NDArray[np.float64]], float],
    mean_block: float,
    b: int = 2000,
    alpha: float = 0.05,
    seed: int | None = None,
) -> tuple[float, float]:
    """Compute a two-sided stationary bootstrap percentile confidence interval.

    Generates ``b`` resamples of length ``len(x)`` by concatenating circularly
    wrapped contiguous blocks with uniform random start indices and geometric
    block lengths ``L ~ Geometric(p)`` on ``{1, 2, ...}``, where
    ``P(L = m) = (1 - p)^(m - 1) * p`` and ``p = 1 / mean_block``. Equivalently,
    each next observation continues circularly with probability ``1 - p`` or
    jumps to a fresh uniform start index with probability ``p``.

    Reference:
        Politis, D. N., & Romano, J. P. (1994). The Stationary Bootstrap. Journal
        of the American Statistical Association, 89(428), 1303-1313.

    Args:
        x: 1D time series of length ``>= 2`` in the natural units of the data
            (e.g. per-period returns). Must contain only finite values.
        stat: Statistic callable taking a 1D ``NDArray[np.float64]`` resample and
            returning a finite scalar in the statistic's natural units.
        mean_block: Expected block length in observation periods (``>= 1.0``).
            Setting ``mean_block == 1.0`` reduces to the IID bootstrap.
        b: Number of bootstrap replicates (integer count ``>= 1``, default 2000).
        alpha: Two-sided significance level in ``(0, 1)`` (dimensionless, default
            0.05 for a 95% confidence interval at quantiles ``alpha / 2`` and
            ``1 - alpha / 2``).
        seed: Optional integer seed passed to ``numpy.random.default_rng`` for
            reproducible resampling.

    Returns:
        Tuple ``(lower, upper)`` representing the ``(1 - alpha)`` percentile
        confidence interval in the same units returned by ``stat``.

    Raises:
        ValueError: If ``x`` is not 1D, has fewer than 2 observations, contains
            non-finite values, ``mean_block < 1``, ``b < 1``, ``alpha`` is not in
            ``(0, 1)``, or ``stat`` returns a non-finite value.
    """
    arr: NDArray[np.float64] = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"x must be 1D, got shape {arr.shape}")
    n = arr.size
    if n < 2:
        raise ValueError(f"x requires at least 2 observations, got {n}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("x must contain only finite values")
    if not math.isfinite(mean_block) or mean_block < 1.0:
        raise ValueError(f"mean_block must be finite and >= 1, got {mean_block}")
    if isinstance(b, bool) or b < 1:
        raise ValueError(f"b must be an integer >= 1, got {b}")
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha}")

    p = 1.0 / mean_block
    rng = np.random.default_rng(seed)
    boot_stats: NDArray[np.float64] = np.empty(b, dtype=np.float64)

    pos: NDArray[np.intp] = np.arange(n, dtype=np.intp)
    chunk_size = max(1, min(b, _TARGET_CHUNK_ELEMENTS // n))

    offset = 0
    while offset < b:
        m = min(chunk_size, b - offset)
        new_block: NDArray[np.bool_] = np.asarray(rng.random((m, n)) < p, dtype=np.bool_)
        new_block[:, 0] = True
        starts: NDArray[np.intp] = np.asarray(rng.integers(0, n, size=(m, n)), dtype=np.intp)
        resets: NDArray[np.intp] = np.asarray(np.where(new_block, pos, 0), dtype=np.intp)
        last_reset: NDArray[np.intp] = np.asarray(
            np.maximum.accumulate(resets, axis=1), dtype=np.intp
        )
        block_starts: NDArray[np.intp] = np.asarray(
            np.take_along_axis(starts, last_reset, axis=1), dtype=np.intp
        )
        indices: NDArray[np.intp] = np.asarray(
            (block_starts + (pos - last_reset)) % n, dtype=np.intp
        )
        samples: NDArray[np.float64] = arr[indices]
        for i in range(m):
            boot_stats[offset + i] = float(stat(samples[i]))
        offset += m

    if not bool(np.all(np.isfinite(boot_stats))):
        raise ValueError("stat returned a non-finite value on a bootstrap resample")

    lower = float(np.quantile(boot_stats, alpha / 2.0))
    upper = float(np.quantile(boot_stats, 1.0 - alpha / 2.0))
    return (lower, upper)
