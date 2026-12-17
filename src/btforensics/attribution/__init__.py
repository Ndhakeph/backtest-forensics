"""Exact 2^k factorial attribution via Shapley values and Harsanyi dividends.

Pure-stdlib package implementing full factorial execution over up to 6 toggles,
Harsanyi / Moebius dividend decomposition (Harsanyi 1963, International Economic Review
4(2):194-220), and cross-checked Shapley allocation (Shapley 1953, Contributions to the
Theory of Games II, Annals of Mathematics Studies 28, 307-317).
"""

from __future__ import annotations

from btforensics.attribution.factorial import (
    ANN_TRUE,
    MAX_FACTORS,
    AttributionError,
    Factor,
    FactorialTable,
    Response,
    Setup,
    ann_log_return,
    coalitions,
    run_factorial,
    sharpe_excess,
)
from btforensics.attribution.shapley import (
    TOL,
    Attribution,
    attribute,
    dividends,
    shapley_by_dividends,
    shapley_by_permutation,
)

__all__ = [
    "ANN_TRUE",
    "MAX_FACTORS",
    "TOL",
    "Attribution",
    "AttributionError",
    "Factor",
    "FactorialTable",
    "Response",
    "Setup",
    "ann_log_return",
    "attribute",
    "coalitions",
    "dividends",
    "run_factorial",
    "shapley_by_dividends",
    "shapley_by_permutation",
    "sharpe_excess",
]
