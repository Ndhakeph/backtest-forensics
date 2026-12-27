"""Compare this project's statistics and charges with an outside recalculation.

``reports/recalculation/`` holds synthetic inputs, a written specification, and the answers
another AI (OpenAI's Codex) worked out from those two alone. This script computes the same
values with ``btforensics`` and prints every one that differs.

    uv run python scripts/recalculation.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from btforensics.attribution.factorial import FactorialTable
from btforensics.attribution.shapley import dividends, shapley_by_permutation
from btforensics.costs.models import IndiaDelivery
from btforensics.integrity.stats import clopper_pearson
from btforensics.stats.bootstrap import stationary_bootstrap_ci
from btforensics.stats.pbo import pbo_cscv
from btforensics.stats.sharpe import (
    dsr,
    expected_max_sr,
    lo_adjusted_sharpe,
    min_trl,
    n_eff_equicorrelation,
    n_eff_participation,
    psr,
    sharpe,
)

FOLDER = Path(__file__).resolve().parent.parent / "reports" / "recalculation"
YEAR = 252
FLAT = 1e-12  # a trial whose returns vary by less than this never moved
RELATIVE = 1e-6
BOOTSTRAP = 0.03  # the two bootstraps use different random draws


def _rows(name: str) -> list[dict[str, str]]:
    with (FOLDER / "data" / f"{name}.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def _shape(x: Any) -> tuple[float, float]:
    """Skewness and raw kurtosis from population moments."""
    d = x - x.mean()
    m2 = (d**2).mean()
    return float((d**3).mean() / m2**1.5), float((d**4).mean() / m2**2)


def _boot_sharpe(x: Any) -> float:
    return sharpe(x) if x.std(ddof=1) > 0 else 0.0


def _single_series() -> dict[str, Any]:
    r = np.array([float(row["excess_return"]) for row in _rows("returns")])
    n = len(r)
    skew, kurt = _shape(r)
    daily = float(r.mean() / r.std(ddof=1))
    low, high = stationary_bootstrap_ci(r, _boot_sharpe, 20, b=20000, seed=1)
    return {
        "A_single_series": {
            "sharpe_per_period": daily,
            "sharpe_annual": sharpe(r),
            "skew": skew,
            "raw_kurtosis": kurt,
            "psr_vs_0": psr(daily, 0.0, n, skew, kurt),
            "psr_vs_0.5_annual": psr(daily, 0.5 / math.sqrt(YEAR), n, skew, kurt),
            "min_track_record_days": min_trl(daily, 0.0, skew, kurt),
            "lo_adjusted_sharpe_q252": lo_adjusted_sharpe(r, 252),
            "lo_adjusted_sharpe_q21": lo_adjusted_sharpe(r, 21),
        },
        "A_bootstrap": {"low": low, "high": high},
    }


def _trials(name: str) -> dict[str, Any]:
    m = np.array([[float(v) for k, v in row.items() if k != "day"] for row in _rows(name)])
    out: dict[str, Any] = {}
    for s in (8, 10, 12):
        result = pbo_cscv(m[len(m) % s :], s)
        logits = np.asarray(result.lambdas)
        out[f"S{s}"] = {
            "pbo": result.pbo,
            "splits": int(logits.size),
            "logit_negative": int((logits < 0).sum()),
            "logit_zero": int((logits == 0).sum()),
            "logit_positive": int((logits > 0).sum()),
        }
    sd = m.std(axis=0, ddof=1)
    moving = sd > FLAT
    srs = np.zeros(m.shape[1])
    srs[moving] = m[:, moving].mean(axis=0) / sd[moving] * math.sqrt(YEAR)
    best = int(srs.argmax())
    skew, kurt = _shape(m[:, best])
    variance = float(srs.var(ddof=1))
    corr = np.corrcoef(m[:, moving].T)
    trials = m.shape[1]
    return out | {
        "best_trial": f"t{best + 1}",
        "best_sharpe_annual": float(srs[best]),
        "variance_of_annual_sharpes": variance,
        "expected_max_sharpe_annual": expected_max_sr(trials, variance),
        "deflated_sharpe": dsr(float(srs[best]), len(m), skew, kurt, trials, variance),
        "n_eff_participation": n_eff_participation(corr),
        "n_eff_average_correlation": n_eff_equicorrelation(corr),
    }


def _deflation(row: dict[str, str]) -> dict[str, float]:
    sr, skew, kurt, n, v = (
        float(row[k])
        for k in (
            "sharpe_annual",
            "skew",
            "raw_kurtosis",
            "n_trials",
            "variance_of_annual_sharpes",
        )
    )
    return {
        "expected_max_sharpe_annual": expected_max_sr(n, v),
        "deflated_sharpe": dsr(sr, int(row["n_days"]), skew, kurt, n, v),
        "min_track_record_days_vs_0": min_trl(sr / math.sqrt(YEAR), 0.0, skew, kurt),
    }


def _shares(name: str) -> dict[str, Any]:
    rows = _rows(name)
    factors = tuple(k for k in rows[0] if k != "value")
    values = {frozenset(f for f in factors if r[f] == "1"): float(r["value"]) for r in rows}
    table = FactorialTable(factors, values)
    return {
        "share": shapley_by_permutation(table),
        "total_change": values[frozenset(factors)] - values[frozenset()],
        "sum_abs_interactions_of_3_or_more": math.fsum(
            abs(v) for s, v in dividends(table).items() if len(s) >= 3
        ),
    }


def _charges(row: dict[str, str]) -> dict[str, str]:
    model = IndiaDelivery(Decimal("20"))
    side = "buy" if row["side"] == "buy" else "sell"
    lines = model.fees(date.fromisoformat(row["date"]), side, float(row["value_rupees"]))
    return {"indirect_tax" if x.name == "gst" else x.name: str(x.amount) for x in lines}


def ours() -> dict[str, Any]:
    """Every value the specification asks for, computed by this project."""
    return _single_series() | {
        "B_trials": {f"trials_{n}": _trials(f"trials_{n}") for n in (15, 8, 5, 7)},
        "C_deflation": {r["case"]: _deflation(r) for r in _rows("deflation_cases")},
        "D_attribution": {
            f"factorial_{n}": _shares(f"factorial_{n}") for n in ("4", "6", "rupees")
        },
        "E_intervals": {
            r["case"]: dict(
                zip(
                    ("low", "high"),
                    clopper_pearson(int(r["successes"]), int(r["trials"])),
                    strict=True,
                )
            )
            for r in _rows("binomial_cases")
        },
        "F_fees": {r["trade"]: _charges(r) for r in _rows("trades")},
    }


def _flat(tree: Any, path: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    if not isinstance(tree, dict):
        return {path: tree}
    return {k: v for name, sub in tree.items() for k, v in _flat(sub, (*path, name)).items()}


def _agree(path: tuple[str, ...], mine: Any, theirs: Any) -> bool:
    if path[0] == "F_fees":
        return Decimal(mine) == Decimal(theirs)
    if isinstance(mine, str):
        return bool(mine == theirs)
    tolerance = BOOTSTRAP if path[0] == "A_bootstrap" else RELATIVE * max(1.0, abs(mine))
    return abs(mine - float(theirs)) <= tolerance


def compare() -> tuple[int, int, list[str]]:
    """How many values were given, how many left blank, and every given one that differs."""
    mine = _flat(ours())
    theirs = _flat(json.loads((FOLDER / "answers.json").read_text()))
    if mine.keys() != theirs.keys():
        raise ValueError("the answer sheet and this script do not cover the same values")
    given = {k: v for k, v in theirs.items() if v is not None}
    wrong = [
        f"{'/'.join(k)}: here {mine[k]}, recalculated {v}"
        for k, v in given.items()
        if not _agree(k, mine[k], v)
    ]
    return len(given), len(theirs) - len(given), wrong


def main() -> int:
    given, blank, wrong = compare()
    for line in wrong:
        print(line)
    print(f"{given - len(wrong)} of {given} recalculated values match; {blank} were left blank")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
