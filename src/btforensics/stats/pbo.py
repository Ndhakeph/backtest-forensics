"""Combinatorially Symmetric Cross-Validation (CSCV) and Probability of Backtest Overfitting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

__all__ = ["PBOResult", "pbo_cscv"]


@dataclass(frozen=True)
class PBOResult:
    """Output of Combinatorially Symmetric Cross-Validation (CSCV).

    Attributes:
        pbo: Probability of Backtest Overfitting in ``[0, 1]`` (dimensionless),
            computed as the fraction of combinations with ``lambda <= 0``.
        lambdas: 1D array of out-of-sample logit relative ranks
            ``ln(omega / (1 - omega))`` across all ``C(S, S/2)`` combinations
            (dimensionless log-odds).
        omegas: 1D array of out-of-sample relative ranks ``rank_oos(n*) / (N + 1)``
            in ``(0, 1)`` across all combinations (dimensionless).
        n_combinations: Number of evaluated train/test partitions ``C(S, S/2)``
            (dimensionless count).
    """

    pbo: float
    lambdas: NDArray[np.float64]
    omegas: NDArray[np.float64]
    n_combinations: int

    @property
    def pbo_ties_split(self) -> float:
        """PBO with a winner ranked exactly at the out-of-sample median counted as half.

        ``pbo`` counts such a winner as overfit, the published convention. With N
        strategies of pure noise that gives (N + 1) / (2N) for odd N, not 1/2 (0.533 at
        N = 15), and 1.0 when every strategy ties, so it errs against the backtest.
        """
        return float(np.mean(self.lambdas < 0.0) + 0.5 * np.mean(self.lambdas == 0.0))


def _average_ranks(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute 1-based ascending ranks (1 = smallest, N = largest) with average ties."""
    n = values.size
    order: NDArray[np.intp] = np.argsort(values, kind="mergesort")
    sorted_vals: NDArray[np.float64] = values[order]
    ranks: NDArray[np.float64] = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * float(i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _split_sharpe(
    block_means: NDArray[np.float64],
    block_ss: NDArray[np.float64],
    block_max_abs: NDArray[np.float64],
    block_len: int,
    indices: list[int],
) -> NDArray[np.float64]:
    """Compute per-period Sharpe (mean / std, ddof=1) for a subset of equal-sized blocks.

    Columns whose sample standard deviation is at or below the zero-variance floor
    ``1e-12 * max(1, max|x|)`` (matching ``btforensics.stats.sharpe.sharpe``) are given
    a Sharpe ratio of ``0.0`` in that split.
    """
    sub_means: NDArray[np.float64] = block_means[indices]
    sub_ss: NDArray[np.float64] = block_ss[indices]
    mu: NDArray[np.float64] = np.asarray(np.mean(sub_means, axis=0), dtype=np.float64)
    diff: NDArray[np.float64] = sub_means - mu
    total_ss: NDArray[np.float64] = np.asarray(
        np.sum(sub_ss, axis=0) + float(block_len) * np.sum(diff * diff, axis=0),
        dtype=np.float64,
    )
    half_t = len(indices) * block_len
    var: NDArray[np.float64] = total_ss / float(half_t - 1)
    std: NDArray[np.float64] = np.asarray(np.sqrt(var), dtype=np.float64)
    max_abs: NDArray[np.float64] = np.asarray(
        np.max(block_max_abs[indices], axis=0), dtype=np.float64
    )
    floor: NDArray[np.float64] = np.asarray(1e-12 * np.maximum(1.0, max_abs), dtype=np.float64)
    zero_var: NDArray[np.bool_] = np.asarray(std <= floor, dtype=np.bool_)
    safe_std: NDArray[np.float64] = np.asarray(np.where(zero_var, 1.0, std), dtype=np.float64)
    return np.asarray(np.where(zero_var, 0.0, mu / safe_std), dtype=np.float64)


def pbo_cscv(perf: NDArray[np.float64], s: int) -> PBOResult:
    """Estimate the Probability of Backtest Overfitting (PBO) via CSCV.

    Partitions the ``T x N`` performance matrix into ``S`` contiguous equal-length
    blocks. For each of the ``C(S, S/2)`` combinations, the training set ``J`` joins
    ``S/2`` blocks in their original order and the test set ``J_bar`` is the
    complement in original order. Each column's performance is its per-period sample
    Sharpe ratio (``mean / std`` with ``ddof=1``); any column whose split sample
    standard deviation is at or below the zero-variance floor
    ``1e-12 * max(1, max|x|)`` (matching :func:`btforensics.stats.sharpe.sharpe`) is
    assigned a Sharpe ratio of ``0.0`` in that split rather than raising. The in-sample
    winner ``n* = argmax(R_is)`` (breaking exact in-sample ties by lowest column index)
    is ranked out-of-sample with 1 = worst and ``N`` = best, using average ranks for
    out-of-sample ties. Relative rank is ``omega = rank_oos(n*) / (N + 1)``, logit is
    ``lambda = ln(omega / (1 - omega))``, and ``PBO`` is the fraction of combinations
    with ``lambda <= 0``.

    Reference:
        Bailey, D. H., Borwein, J., Lopez de Prado, M., & Zhu, Q. J. (2017). The
        Probability of Backtest Overfitting. Journal of Computational Finance,
        20(4), 39-69.

    Args:
        perf: 2D array of shape ``(T, N)`` containing per-period excess returns
            (dimensionless return per observation period) for ``N >= 2`` strategies
            over ``T >= 4`` periods.
        s: Number of contiguous sub-period blocks (even integer ``>= 2`` that divides
            ``T``).

    Returns:
        :class:`PBOResult` containing ``pbo`` in ``[0, 1]`` (dimensionless),
        ``lambdas`` (dimensionless log-odds), ``omegas`` in ``(0, 1)``
        (dimensionless), and ``n_combinations`` (count).

    Raises:
        ValueError: If ``perf`` is not 2D, has fewer than 2 strategies, has non-finite
            entries, ``s`` is odd or ``< 2`` or does not divide ``T``, or each
            train/test split has fewer than 2 observations.
    """
    arr: NDArray[np.float64] = np.asarray(perf, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"perf must be 2D (T x N), got shape {arr.shape}")
    t_obs, n_strat = arr.shape
    if t_obs < 2:
        raise ValueError(f"perf requires at least 2 observations, got {t_obs}")
    if n_strat < 2:
        raise ValueError(f"perf requires at least 2 strategies, got {n_strat}")
    if isinstance(s, bool) or s < 2 or s % 2 != 0:
        raise ValueError(f"s must be an even integer >= 2, got {s}")
    if t_obs % s != 0:
        raise ValueError(f"s ({s}) must evenly divide T ({t_obs})")
    if t_obs // 2 < 2:
        raise ValueError(
            f"each train/test split requires at least 2 observations, got {t_obs // 2}"
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("perf must contain only finite values")

    block_len = t_obs // s
    blocks: NDArray[np.float64] = arr.reshape(s, block_len, n_strat)
    block_means: NDArray[np.float64] = np.asarray(np.mean(blocks, axis=1), dtype=np.float64)
    centered: NDArray[np.float64] = blocks - block_means[:, np.newaxis, :]
    block_ss: NDArray[np.float64] = np.asarray(
        np.sum(centered * centered, axis=1), dtype=np.float64
    )
    block_max_abs: NDArray[np.float64] = np.asarray(
        np.max(np.abs(blocks), axis=1), dtype=np.float64
    )

    half_s = s // 2
    n_comb = math.comb(s, half_s)
    omegas: NDArray[np.float64] = np.empty(n_comb, dtype=np.float64)
    lambdas: NDArray[np.float64] = np.empty(n_comb, dtype=np.float64)

    all_blocks = range(s)
    denom_rank = float(n_strat + 1)
    for idx, train_tuple in enumerate(combinations(all_blocks, half_s)):
        train_set = set(train_tuple)
        train_idx = list(train_tuple)
        test_idx = [i for i in all_blocks if i not in train_set]

        sr_is = _split_sharpe(block_means, block_ss, block_max_abs, block_len, train_idx)
        sr_oos = _split_sharpe(block_means, block_ss, block_max_abs, block_len, test_idx)

        n_star = int(np.argmax(sr_is))
        ranks_oos = _average_ranks(sr_oos)
        omega = float(ranks_oos[n_star]) / denom_rank
        omegas[idx] = omega
        lambdas[idx] = math.log(omega / (1.0 - omega))

    pbo = float(np.mean(lambdas <= 0.0))
    return PBOResult(
        pbo=pbo,
        lambdas=lambdas,
        omegas=omegas,
        n_combinations=n_comb,
    )
