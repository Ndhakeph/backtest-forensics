"""Pre-registered NSE case study: naive vs audited backtest, certification, attribution, deflation.

Implements the contract in reports/preregistration.md:
1. Run all 15 strategy variants under the naive configuration and select the highest reported
   Sharpe (ties broken by GRID order).
2. Certify the naive winner and record its verdict and failing probes.
3. Run the 2^6 factorial over NAIVE_FACTORS from audited to naive for two responses:
   primary = reported Sharpe (the single place rec.metrics is read, because the question is why
   the naive backtest reported that number) and secondary = recomputed annualised log return.
4. Run all 15 variants audited, recomputing daily excess returns and metrics from each ledger,
   then compute PSR(0), MinTRL(0.05), DSR(N=15) + sensitivity, CSCV PBO (S in {8, 10, 12, 16}),
   stationary bootstrap 95% CI, Lo's eta, intrabar interval, and risk-free rate sensitivity.
5. Write results.json, report.md, and two plain ASCII SVG charts, waterfall.svg and headline.svg.
"""

from __future__ import annotations

import html
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from btforensics import intrabar
from btforensics.attribution.factorial import (
    ANN_TRUE,
    Factor,
    FactorialTable,
    Response,
    Setup,
    ann_log_return,
    coalitions,
    run_factorial,
)
from btforensics.attribution.shapley import Attribution, attribute, shapley_by_dividends
from btforensics.costs.models import BrokerageOnly, IndiaDelivery
from btforensics.data.loader import files_for, load, read_rows, sha256
from btforensics.data.market import CLOSE_MIN, AuxSeries, Market
from btforensics.engine.config import ExecutionConfig
from btforensics.engine.record import RunRecord
from btforensics.engine.run import make_backtest
from btforensics.engine.strategies import MACrossover, Momentum12_1, RSIReversion
from btforensics.engine.strategy import Strategy
from btforensics.integrity.certify import Certificate, certify
from btforensics.integrity.invariants import recompute_metrics
from btforensics.stats.bootstrap import stationary_bootstrap_ci
from btforensics.stats.pbo import pbo_cscv
from btforensics.stats.sharpe import (
    dsr,
    dsr_sensitivity,
    lo_adjusted_sharpe,
    lo_eta,
    min_trl,
    psr,
    sharpe,
)

DEFAULT_RF: float = 0.065
RF_SENSITIVITY_EXTRA: tuple[float, ...] = (0.05, 0.08)
PBO_S_PRIMARY: int = 10
PBO_S_GRID: tuple[int, ...] = (8, 10, 12, 16)
SWEEP_BARS = 256  # bars F-sweep tests per certificate; all of them would take hours
DSR_THRESHOLD: float = 0.95
PBO_THRESHOLD: float = 0.5
BOOTSTRAP_MEAN_BLOCK: float = 20.0
BOOTSTRAP_REPLICATES: int = 2000
MIN_TRL_ALPHA: float = 0.05
VERDICT_EDGE: str = "evidence of edge after costs"
VERDICT_NO_EDGE: str = "no evidence of edge after costs"
VERDICT_NOT_COMPUTABLE: str = "not computable"

AUDITED: ExecutionConfig = ExecutionConfig(stop_pct=0.05, target_pct=0.10)
AUDITED_COSTS: IndiaDelivery = IndiaDelivery()
NAIVE_COSTS: BrokerageOnly = BrokerageOnly(Decimal("20"))
NAIVE: ExecutionConfig = ExecutionConfig(
    stop_pct=0.05,
    target_pct=0.10,
    zscore="full_sample",
    adjustment="full_sample_back",
    rf_from="auction_date",
    stop_fill="at_stop",
    ann_factor=365.0,
)


def _apply_t3(setup: Setup) -> Setup:
    return replace(setup, cfg=replace(setup.cfg, zscore="full_sample"))


def _apply_t5(setup: Setup) -> Setup:
    return replace(setup, cfg=replace(setup.cfg, adjustment="full_sample_back"))


def _apply_t6(setup: Setup) -> Setup:
    return replace(setup, cfg=replace(setup.cfg, rf_from="auction_date"))


def _apply_x1(setup: Setup) -> Setup:
    return replace(setup, cfg=replace(setup.cfg, stop_fill="at_stop"))


def _apply_costs(setup: Setup) -> Setup:
    return replace(setup, costs=NAIVE_COSTS)


def _apply_m1(setup: Setup) -> Setup:
    return replace(setup, cfg=replace(setup.cfg, ann_factor=365.0))


NAIVE_FACTORS: tuple[Factor, ...] = (
    Factor("T3", _apply_t3),
    Factor("T5", _apply_t5),
    Factor("T6", _apply_t6),
    Factor("X1", _apply_x1),
    Factor("COSTS", _apply_costs),
    Factor("M1", _apply_m1),
)

GRID: tuple[tuple[str, Strategy], ...] = (
    ("ma_5_50", MACrossover(5, 50)),
    ("ma_5_100", MACrossover(5, 100)),
    ("ma_5_200", MACrossover(5, 200)),
    ("ma_10_50", MACrossover(10, 50)),
    ("ma_10_100", MACrossover(10, 100)),
    ("ma_10_200", MACrossover(10, 200)),
    ("ma_20_50", MACrossover(20, 50)),
    ("ma_20_100", MACrossover(20, 100)),
    ("ma_20_200", MACrossover(20, 200)),
    ("mom_top2", Momentum12_1(2, rebalance_every=21)),
    ("mom_top3", Momentum12_1(3, rebalance_every=21)),
    ("rsi_25_50", RSIReversion(25, 50, period=14)),
    ("rsi_25_60", RSIReversion(25, 60, period=14)),
    ("rsi_30_50", RSIReversion(30, 50, period=14)),
    ("rsi_30_60", RSIReversion(30, 60, period=14)),
)


@dataclass(frozen=True, slots=True)
class ResponseAttribution:
    """Factorial table, dual-method Shapley split (when computable), null factors, None cells."""

    response: str
    table: FactorialTable
    attribution: Attribution | None
    phi_by_dividends: Mapping[str, float] | None
    null_factors: tuple[str, ...]
    none_cells: tuple[frozenset[str], ...]


def with_constant_rf(market: Market, annual: float = DEFAULT_RF) -> Market:
    """Append aux series 'rf' with a constant annual rate stamped at each bar's close."""
    if not math.isfinite(annual):
        raise ValueError(f"annual risk-free rate must be finite, got {annual!r}")
    if any(a.name == "rf" for a in market.aux):
        raise ValueError("aux series 'rf' already present")
    n = len(market)
    series = AuxSeries(
        name="rf",
        values=(float(annual),) * n,
        known_at=tuple((i, CLOSE_MIN) for i in range(n)),
    )
    return replace(market, aux=(*market.aux, series))


def audited_setup(strategy: Strategy, initial_cash: float = 1_000_000.0) -> Setup:
    """Reference audited configuration for a grid strategy."""
    return Setup(strategy=strategy, cfg=AUDITED, costs=AUDITED_COSTS, initial_cash=initial_cash)


def naive_setup(strategy: Strategy, initial_cash: float = 1_000_000.0) -> Setup:
    """Naive configuration formed by applying all six pre-registered factors to audited."""
    setup = audited_setup(strategy, initial_cash=initial_cash)
    for factor in NAIVE_FACTORS:
        setup = factor.apply(setup)
    return setup


def verdict_for(dsr_value: float | None, pbo_s10: float | None) -> str:
    """Apply the pre-registered thresholds: DSR > 0.95 and PBO(S=10) < 0.5.

    A threshold that could not be evaluated gives "not computable", never a silent
    "no evidence": a missing number is not evidence either way.
    """
    if (
        dsr_value is None
        or pbo_s10 is None
        or not math.isfinite(dsr_value)
        or not math.isfinite(pbo_s10)
    ):
        return VERDICT_NOT_COMPUTABLE
    if dsr_value > DSR_THRESHOLD and pbo_s10 < PBO_THRESHOLD:
        return VERDICT_EDGE
    return VERDICT_NO_EDGE


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _reported_sharpe(rec: RunRecord) -> float:
    """Backtest's own reported Sharpe: used only for naive selection and primary attribution."""
    return rec.metrics.sharpe


def _is_null_factor(table: FactorialTable, name: str) -> bool:
    return all(
        val is not None and table.values.get(coalition | frozenset((name,))) == val
        for coalition, val in table.values.items()
        if name not in coalition
    )


def find_null_factors(table: FactorialTable) -> tuple[str, ...]:
    """Factors whose inclusion leaves every finite factorial cell pair unchanged."""
    return tuple(name for name in table.factors if _is_null_factor(table, name))


def _evaluate_response(
    name: str,
    market: Market,
    base: Setup,
    factors: Sequence[Factor],
    response: Response,
) -> ResponseAttribution:
    table = run_factorial(market, base, factors, response)
    none_cells = tuple(c for c in coalitions(table.factors) if table.values.get(c) is None)
    nulls = find_null_factors(table)
    if none_cells:
        return ResponseAttribution(
            response=name,
            table=table,
            attribution=None,
            phi_by_dividends=None,
            null_factors=nulls,
            none_cells=none_cells,
        )
    attr = attribute(table)
    phi_div = shapley_by_dividends(table)
    return ResponseAttribution(
        response=name,
        table=table,
        attribution=attr,
        phi_by_dividends=phi_div,
        null_factors=nulls,
        none_cells=(),
    )


def run_attribution(
    market: Market,
    strategy: Strategy,
    factors: Sequence[Factor] = NAIVE_FACTORS,
    *,
    initial_cash: float = 1_000_000.0,
) -> dict[str, ResponseAttribution]:
    """Run primary (reported Sharpe) and secondary (annualised log return) factorials."""
    base = audited_setup(strategy, initial_cash=initial_cash)
    return {
        "primary": _evaluate_response("reported_sharpe", market, base, factors, _reported_sharpe),
        "secondary": _evaluate_response("ann_log_return", market, base, factors, ann_log_return),
    }


def _daily_excess_returns(rec: RunRecord, rf: float) -> NDArray[np.float64]:
    """Recompute daily excess returns from ledger equity ratios minus rf / 252."""
    rf_daily = rf / ANN_TRUE
    prev = rec.initial_cash
    out: NDArray[np.float64] = np.empty(len(rec.ledger), dtype=np.float64)
    for i, row in enumerate(rec.ledger):
        out[i] = (row.equity / prev - 1.0 - rf_daily) if prev != 0.0 else math.nan
        prev = row.equity
    return out


def _audited_sharpe(excess: NDArray[np.float64]) -> tuple[float, float, bool]:
    """Annualised and per-period sample Sharpe; zero-variance series return 0.0 and no_trades."""
    try:
        sr_ann = sharpe(excess, periods_per_year=ANN_TRUE)
        sr_per = sharpe(excess, periods_per_year=1.0)
    except ValueError:
        return 0.0, 0.0, True
    return sr_ann, sr_per, False


def _skew_and_raw_kurtosis(excess: NDArray[np.float64]) -> tuple[float, float]:
    """Sample skewness and raw (non-excess, 3 for normal) kurtosis of daily excess returns."""
    mean = float(np.mean(excess))
    centered: NDArray[np.float64] = excess - mean
    m2 = float(np.mean(centered * centered))
    if not math.isfinite(m2) or m2 <= 1e-24:
        return 0.0, 3.0
    m3 = float(np.mean(centered**3))
    m4 = float(np.mean(centered**4))
    return m3 / (m2**1.5), m4 / (m2 * m2)


def _correlation_matrix(
    excess_cols: Sequence[NDArray[np.float64]],
    active_mask: Sequence[bool],
) -> NDArray[np.float64]:
    """Symmetric PSD correlation matrix across variants with non-zero return variance."""
    active = [col for col, ok in zip(excess_cols, active_mask, strict=True) if ok]
    if len(active) <= 1:
        return np.ones((1, 1), dtype=np.float64)
    mat: NDArray[np.float64] = np.column_stack(active)
    corr: NDArray[np.float64] = np.asarray(np.corrcoef(mat, rowvar=False), dtype=np.float64)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _lo_diagnostics(
    excess: NDArray[np.float64], q: int = 252
) -> tuple[float | None, float | None, float | None]:
    """Lo's eta(q), eta(q) / sqrt(q), and Lo-adjusted Sharpe; None when series is too short."""
    if excess.size < q:
        return None, None, None
    centered: NDArray[np.float64] = excess - float(np.mean(excess))
    ss = float(np.dot(centered, centered))
    if not math.isfinite(ss) or ss <= 0.0:
        return None, None, None
    autocorrs: NDArray[np.float64] = np.empty(q - 1, dtype=np.float64)
    for lag in range(1, q):
        autocorrs[lag - 1] = float(np.dot(centered[lag:], centered[:-lag])) / ss
    try:
        eta = lo_eta(q, autocorrs)
        adj_sr = lo_adjusted_sharpe(excess, q)
    except ValueError:
        return None, None, None
    return eta, eta / math.sqrt(float(q)), adj_sr


def _pbo_grid(
    excess_cols: Sequence[NDArray[np.float64]],
    active_mask: Sequence[bool],
) -> dict[str, dict[str, object]]:
    """Evaluate CSCV PBO across S in {8, 10, 12, 16}, trimming T from the start."""
    active = [col for col, ok in zip(excess_cols, active_mask, strict=True) if ok]
    out: dict[str, dict[str, object]] = {}
    for s in PBO_S_GRID:
        key = str(s)
        if len(active) < 2:
            out[key] = {
                "s": s,
                "trimmed_rows": 0,
                "n_strategies": len(active),
                "pbo": None,
                "n_combinations": None,
                "note": "fewer than 2 active variants",
            }
            continue
        mat: NDArray[np.float64] = np.column_stack(active)
        rem = mat.shape[0] % s
        trimmed: NDArray[np.float64] = mat[rem:, :]
        try:
            res = pbo_cscv(trimmed, s)
        except ValueError as exc:
            out[key] = {
                "s": s,
                "trimmed_rows": int(trimmed.shape[0]),
                "n_strategies": int(trimmed.shape[1]),
                "pbo": None,
                "n_combinations": None,
                "note": str(exc),
            }
        else:
            out[key] = {
                "s": s,
                "trimmed_rows": int(trimmed.shape[0]),
                "n_strategies": int(trimmed.shape[1]),
                "pbo": res.pbo,
                "n_combinations": res.n_combinations,
                "note": None,
            }
    return out


def _boot_sharpe(sample: NDArray[np.float64]) -> float:
    """Bootstrap statistic callback; maps zero-variance resamples to 0.0."""
    try:
        return sharpe(sample, periods_per_year=ANN_TRUE)
    except ValueError:
        return 0.0


def _calendar_note(manifest_path: Path, market: Market) -> dict[str, object]:
    """Count and list dates dropped because not every traded CSV contains them."""
    raw = json.loads(manifest_path.read_text())
    root = manifest_path.parent
    traded: list[str] = list(raw["symbols"])
    index: str | None = raw.get("index")
    by_symbol_dates: dict[str, set[str]] = {
        s: {r.day.isoformat() for r in read_rows(root / files_for(raw, s))} for s in traded
    }
    kept = {d.isoformat() for d in market.dates}
    union_traded = {d for dates in by_symbol_dates.values() for d in dates}
    dropped = sorted(union_traded - kept)
    missing_by_date = {d: [s for s in traded if d not in by_symbol_dates[s]] for d in dropped}
    index_carried: list[str] = []
    if index is not None:
        idx_dates = {r.day.isoformat() for r in read_rows(root / files_for(raw, index))}
        index_carried = sorted(kept - idx_dates)
    return {
        "n_dates": len(market.dates),
        "start": market.dates[0].isoformat(),
        "end": market.dates[-1].isoformat(),
        "dropped_count": len(dropped),
        "dropped_dates": dropped,
        "missing_by_date": missing_by_date,
        "index_symbol": index,
        "index_carried_forward_count": len(index_carried),
        "index_carried_forward_dates": index_carried,
    }


def _serialize_certificate(cert: Certificate) -> dict[str, object]:
    return {
        "verdict": cert.verdict,
        "failing": sorted(cert.failing()),
        "r": cert.r,
        "seed": cert.seed,
        "probes": [
            {
                "probe": p.probe,
                "verdict": p.verdict,
                "samples": p.samples,
                "live": p.live,
                "detected": p.detected,
                "errors": p.errors,
                "first_bar": p.first_bar,
                "detail": p.detail,
                "ci": [p.ci[0], p.ci[1]] if p.ci is not None else None,
            }
            for p in cert.results
        ],
    }


def _serialize_response_attribution(res: ResponseAttribution) -> dict[str, object]:
    factors = res.table.factors
    none_cells = [[f for f in factors if f in cell] for cell in res.none_cells]
    if res.attribution is None or res.phi_by_dividends is None:
        return {
            "response": res.response,
            "computable": False,
            "status": "not computable",
            "null_factors": list(res.null_factors),
            "none_cells": none_cells,
            "v_none": None,
            "v_all": None,
            "phi": None,
            "phi_by_dividends": None,
            "max_method_diff": None,
            "main_effects": None,
            "pairwise": None,
            "higher_order_mass": None,
        }
    attr = res.attribution
    phi_div = res.phi_by_dividends
    max_diff = max((abs(attr.phi[k] - phi_div[k]) for k in attr.factors), default=0.0)
    return {
        "response": res.response,
        "computable": True,
        "status": "ok",
        "null_factors": list(res.null_factors),
        "none_cells": [],
        "v_none": attr.v_none,
        "v_all": attr.v_all,
        "phi": {k: attr.phi[k] for k in attr.factors},
        "phi_by_dividends": {k: phi_div[k] for k in attr.factors},
        "max_method_diff": max_diff,
        "main_effects": {k: attr.main_effects[k] for k in attr.factors},
        "pairwise": {f"{a}:{b}": v for (a, b), v in attr.pairwise.items()},
        "higher_order_mass": attr.higher_order_mass,
    }


def _serialize_intrabar(iv: intrabar.IntrabarInterval) -> dict[str, object]:
    return {
        "bounds": {
            k: [_finite_or_none(lo), _finite_or_none(hi)] for k, (lo, hi) in iv.bounds.items()
        },
        "ambiguous_bars": list(iv.ambiguous_bars),
    }


WATERFALL_CAPTIONS: dict[str, str] = {
    "Audited": "bugs removed",
    "T3": "z-score leak",
    "T5": "split leak",
    "T6": "rate leak",
    "X1": "gap stops",
    "COSTS": "no fees",
    "M1": "365-day year",
    "Naive": "as reported",
}
"""Plain-English second line under each waterfall bar, so the codes read on their own."""


def _nice_step(raw: float) -> float:
    """The smallest of 1, 2, 2.5 or 5 times a power of ten that is at least ``raw``."""
    scale = 10.0 ** math.floor(math.log10(raw))
    return next(m * scale for m in (1.0, 2.0, 2.5, 5.0, 10.0) if m * scale >= raw * (1.0 - 1e-9))


def _tick_label(value: float) -> str:
    text = f"{value:.4f}".rstrip("0")
    return "0" if float(text) == 0.0 else text + "0" if text.endswith(".") else text


def render_waterfall_svg(primary: ResponseAttribution, winner_label: str) -> str:
    """Render a plain ASCII SVG waterfall from audited to naive reported Sharpe."""
    title = html.escape("What each planted bug added to the reported Sharpe ratio", quote=True)
    if primary.attribution is None:
        msg = html.escape(
            f"Attribution not computable: {len(primary.none_cells)} non-finite cell(s).",
            quote=True,
        )
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 120" '
            'width="760" height="120">\n'
            '  <rect width="760" height="120" fill="#ffffff"/>\n'
            '  <text x="24" y="42" font-family="sans-serif" font-size="16" '
            f'font-weight="bold" fill="#222222">{title}</text>\n'
            '  <text x="24" y="78" font-family="sans-serif" font-size="13" '
            f'fill="#a93226">{msg}</text>\n'
            "</svg>\n"
        )

    attr = primary.attribution
    bars: list[tuple[str, float, float, float, str]] = [
        ("Audited", 0.0, attr.v_none, attr.v_none, "total")
    ]
    running = attr.v_none
    for name in attr.factors:
        delta = attr.phi[name]
        nxt = running + delta
        kind = "zero" if delta == 0.0 else ("pos" if delta > 0.0 else "neg")
        bars.append((name, running, nxt, delta, kind))
        running = nxt
    bars.append(("Naive", 0.0, attr.v_all, attr.v_all, "total"))

    pts = [0.0, *(v for _, y0, y1, _, _ in bars for v in (y0, y1))]
    y_min, y_max = min(pts), max(pts)
    span = y_max - y_min
    if span < 1e-9:
        y_min -= 0.5
        y_max += 0.5
        span = 1.0
    tick = _nice_step(span / 6.0)
    lo = math.floor((y_min - 0.02 * span) / tick) * tick if y_min < 0.0 else 0.0
    hi = math.ceil((y_max + 0.08 * span) / tick) * tick

    width, height = 760, 412
    left, right, top, bottom = 72.0, 736.0, 56.0, 336.0
    plot_h = bottom - top
    plot_w = right - left

    def y_px(val: float) -> float:
        return top + (hi - val) / (hi - lo) * plot_h

    colors = {
        "total": "#34495e",
        "pos": "#c0392b",
        "neg": "#2e86ab",
        "zero": "#7f8c8d",
    }

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        '  <text x="72" y="32" font-family="sans-serif" font-size="16" '
        f'font-weight="bold" fill="#222222">{title}</text>',
    ]

    for tick_i in range(round((hi - lo) / tick) + 1):
        val = lo + tick_i * tick
        yp = y_px(val)
        lines.append(
            f'  <line x1="{left:.1f}" y1="{yp:.1f}" x2="{right:.1f}" y2="{yp:.1f}" '
            'stroke="#e6e6e6" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{left - 8.0:.1f}" y="{yp + 4.0:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11" fill="#555555">{_tick_label(val)}</text>'
        )

    y_zero = y_px(0.0)
    lines.append(
        f'  <line x1="{left:.1f}" y1="{y_zero:.1f}" x2="{right:.1f}" y2="{y_zero:.1f}" '
        'stroke="#555555" stroke-width="1.2"/>'
    )

    step = plot_w / len(bars)
    bar_w = step * 0.56
    for idx, (label, y0, y1, val, kind) in enumerate(bars):
        x = left + idx * step + (step - bar_w) / 2.0
        p0, p1 = y_px(y0), y_px(y1)
        y_top = min(p0, p1)
        bar_h = max(abs(p1 - p0), 2.0)
        if kind == "zero":
            y_top = p0 - 1.0
        color = colors[kind]
        lines.append(
            f'  <rect x="{x:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
            f'fill="{color}"/>'
        )
        if idx < len(bars) - 1:
            next_x = left + (idx + 1) * step + (step - bar_w) / 2.0
            conn_y = y_px(y1)
            lines.append(
                f'  <line x1="{x + bar_w:.1f}" y1="{conn_y:.1f}" x2="{next_x:.1f}" '
                f'y2="{conn_y:.1f}" stroke="#999999" stroke-width="1" stroke-dasharray="3,3"/>'
            )
        cx = x + bar_w / 2.0
        val_txt = f"{val:.3f}" if kind == "total" else f"{val:+.3f}"
        label_y = y_top - 6.0 if val >= 0.0 else y_top + bar_h + 13.0
        lines.append(
            f'  <text x="{cx:.1f}" y="{label_y:.1f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11" fill="#222222">{val_txt}</text>'
        )
        safe_label = html.escape(label, quote=True)
        lines.append(
            f'  <text x="{cx:.1f}" y="{bottom + 22.0:.1f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="12" fill="#222222">{safe_label}</text>'
        )
        caption = html.escape(WATERFALL_CAPTIONS.get(label, ""), quote=True)
        if caption:
            lines.append(
                f'  <text x="{cx:.1f}" y="{bottom + 37.0:.1f}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="10" fill="#666666">{caption}</text>'
            )

    lines.append(
        f'  <text x="{left:.1f}" y="{height - 12}" font-family="sans-serif" '
        'font-size="10" fill="#666666">'
        + html.escape(
            f"Variant {winner_label}. The gap is split by Shapley values over every on/off "
            f"combination of the {len(attr.factors)} bugs.",
            quote=True,
        )
        + "</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


HEADLINE_LABELS: dict[str, str] = {
    "T3": "Average taken over future prices",
    "T5": "Old prices adjusted for later splits",
    "T6": "Interest rate read before it was published",
    "X1": "Stops filled at prices the market skipped",
    "COSTS": "Trading fees left out",
    "M1": "Year counted as 365 trading days, not 252",
}
"""What each planted bug did, in words a reader needs no background for."""


def render_headline_svg(primary: ResponseAttribution) -> str:
    """The README's opening chart: from the reported Sharpe ratio down to the audited one."""
    attr = primary.attribution
    if attr is None:
        return render_waterfall_svg(primary, "")

    moved = sorted((n for n in attr.factors if attr.phi[n] != 0.0), key=lambda n: -attr.phi[n])
    # Each row is (label, bar start, bar end, printed value, colour).
    rows = [("What the backtest reported", 0.0, attr.v_all, f"{attr.v_all:.2f}", "#34495e")]
    running = attr.v_all
    for name in moved:
        after = running - attr.phi[name]
        rows.append((HEADLINE_LABELS[name], running, after, f"{after - running:+.2f}", "#c0392b"))
        running = after
    rows.append(("What is left after the audit", 0.0, attr.v_none, f"{attr.v_none:.2f}", "#257de0"))

    ends = [v for _, start, end, _, _ in rows for v in (start, end)]
    lo, hi = min(0.0, *ends), max(0.0, *ends)
    left, right, top, pitch, bar_h = 330.0, 690.0, 84.0, 38.0, 22.0
    scale = (right - left) / ((hi - lo) or 1.0)
    width, height = 760, round(top + pitch * len(rows) + 34.0)
    nil = len(attr.factors) - len(moved)
    note = f"This copy of the backtest has {len(attr.factors)} planted bugs."
    if nil:
        note += f" The other {nil} did not change this result."

    def text(x: float, y: float, size: int, fill: str, body: str, extra: str = "") -> str:
        return (
            f'  <text x="{x:.1f}" y="{y:.1f}" font-family="sans-serif" font-size="{size}" '
            f'fill="{fill}"{extra}>{html.escape(body, quote=True)}</text>'
        )

    bold = ' font-weight="bold"'
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        text(
            24.0,
            34.0,
            18,
            "#191919",
            "One strategy, before and after its backtest is audited",
            bold,
        ),
        text(24.0, 57.0, 13, "#666666", "Sharpe ratio: return per unit of risk. Higher is better."),
    ]
    for i, (label, start, end, value, colour) in enumerate(rows):
        y = top + pitch * i
        x0, x1 = (left + (min(start, end) - lo) * scale, left + (max(start, end) - lo) * scale)
        weight = bold if i in (0, len(rows) - 1) else ""
        lines.append(
            text(left - 14.0, y + 16.0, 13, "#191919", label, f' text-anchor="end"{weight}')
        )
        lines.append(
            f'  <rect x="{x0:.1f}" y="{y:.1f}" width="{max(x1 - x0, 2.0):.1f}" '
            f'height="{bar_h:.1f}" rx="2" fill="{colour}"/>'
        )
        lines.append(text(x1 + 8.0, y + 16.0, 14, "#191919", value, weight))
        if i < len(rows) - 1:
            x = left + (end - lo) * scale
            lines.append(
                f'  <line x1="{x:.1f}" y1="{y + bar_h:.1f}" x2="{x:.1f}" y2="{y + pitch:.1f}" '
                'stroke="#999999" stroke-width="1"/>'
            )
    lines.append(text(24.0, height - 14.0, 12, "#666666", note))
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _fmt_opt(val: object, fmt: str = ".4f") -> str:
    if val is None:
        return "n/a"
    if isinstance(val, float):
        return format(val, fmt)
    return str(val)


def _render_certificate(title: str, cert: Certificate) -> list[str]:
    failing = ", ".join(sorted(cert.failing())) or "none"
    lines = [
        "",
        f"## {title}",
        "",
        f"- Overall verdict: **{cert.verdict}** (r = {cert.r}, seed = {cert.seed})",
        f"- Failing probes/invariants: {failing}",
        "",
        "| Probe | Verdict | Detected / Live | Samples | Errors | First bar | Detail |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for p in cert.results:
        fb = "-" if p.first_bar is None else str(p.first_bar)
        lines.append(
            f"| {p.probe} | {p.verdict} | {p.detected}/{p.live} | {p.samples} | "
            f"{p.errors} | {fb} | {p.detail} |"
        )
    return lines


def _render_attribution_section(
    title: str,
    res: ResponseAttribution,
) -> list[str]:
    lines = [f"### {title} (`{res.response}`)", ""]
    if res.attribution is None or res.phi_by_dividends is None:
        lines.append("Status: **not computable** (one or more factorial cells are non-finite).")
        lines.append("")
        lines.append("Non-finite (None) cells:")
        for cell in res.none_cells:
            names = [f for f in res.table.factors if f in cell]
            label = "{" + ", ".join(names) + "}"
            lines.append(f"- `{label}`")
        lines.append("")
        null_txt = ", ".join(res.null_factors) if res.null_factors else "none"
        lines.append(f"Null factors (over finite pairs): {null_txt}")
        lines.append("")
        return lines

    attr = res.attribution
    phi_div = res.phi_by_dividends
    phi_sum = math.fsum(attr.phi.values())
    max_diff = max((abs(attr.phi[k] - phi_div[k]) for k in attr.factors), default=0.0)
    null_set = set(res.null_factors)
    null_txt = ", ".join(res.null_factors) if res.null_factors else "none"

    lines.extend(
        [
            f"- Audited `v(none)`: {attr.v_none:.6f}",
            f"- Naive `v(all)`: {attr.v_all:.6f}",
            f"- Total change `v(all) - v(none)`: {attr.v_all - attr.v_none:+.6f}",
            f"- Sum of Shapley values `sum(phi)`: {phi_sum:+.6f}",
            f"- Max |phi_perm - phi_div|: {max_diff:.3e}",
            f"- Higher-order L1 mass (|S| >= 3): {attr.higher_order_mass:.6f}",
            f"- Null factors: {null_txt}",
            "",
            "| Factor | Shapley phi (perm) | Shapley phi (div) | Main effect | Null |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for name in attr.factors:
        is_null = "yes" if name in null_set else "no"
        lines.append(
            f"| {name} | {attr.phi[name]:+.6f} | {phi_div[name]:+.6f} | "
            f"{attr.main_effects[name]:+.6f} | {is_null} |"
        )
    lines.extend(
        [
            "",
            "| Pairwise interaction | Harsanyi dividend |",
            "|---|---:|",
        ]
    )
    for (a, b), val in attr.pairwise.items():
        lines.append(f"| {a} : {b} | {val:+.6f} |")
    lines.append("")
    return lines


def _render_report(
    payload: Mapping[str, object],
    cert: Certificate,
    audited_cert: Certificate,
    attributions: Mapping[str, ResponseAttribution],
) -> str:
    """Render the complete ASCII markdown report with every pre-registered section."""
    inputs = payload["inputs"]
    naive = payload["naive"]
    audited = payload["audited"]
    calendar = payload["calendar"]
    assert isinstance(inputs, dict)
    assert isinstance(naive, dict)
    assert isinstance(audited, dict)
    assert isinstance(calendar, dict)

    verdict = str(payload["verdict"])
    commit_txt = str(inputs["commit"]) if inputs["commit"] is not None else "not provided"
    pbo_s10 = audited["pbo_s10"]
    dsr_val = audited["dsr_declared"]

    lines: list[str] = [
        "# Case Study Report: Naive vs Audited Backtest",
        "",
        f"- Manifest: `{inputs['manifest_path']}` (SHA-256: `{inputs['manifest_sha256']}`)",
        f"- Commit: `{commit_txt}`",
        f"- Range: {calendar['start']} to {calendar['end']} ({calendar['n_dates']} trading days)",
        f"- Grid size: N = {inputs['n_trials']} declared variants; certifier r = {inputs['r']}, "
        f"seed = {inputs['seed']}; baseline rf = {float(inputs['rf']) * 100:.2f}%",
        "",
        "## Verdict",
        "",
        f"**Verdict: {verdict}**",
        "",
        f"- DSR (declared N = 15): {_fmt_opt(dsr_val)} (threshold > {DSR_THRESHOLD:.2f})",
        f"- PBO (CSCV, S = 10): {_fmt_opt(pbo_s10)} (threshold < {PBO_THRESHOLD:.2f})",
        "- Survivorship note: the traded universe is chosen with hindsight, so every return "
        "in this report is biased upward by survivorship.",
        "",
        "## Naive headline",
        "",
        f"- Selected winner: `{naive['winner']}` ({naive['winner_strategy']})",
        f"- Naive reported Sharpe: {_fmt_opt(naive['reported_sharpe'])}",
        f"- Recomputed annualised log return: {_fmt_opt(naive['ann_log_return'])}",
        "- Survivorship note: this headline return is biased upward by survivorship.",
        "",
        "| Variant | Strategy | Naive reported Sharpe |",
        "|---|---|---:|",
    ]
    naive_grid = naive["grid"]
    assert isinstance(naive_grid, list)
    for row in naive_grid:
        assert isinstance(row, dict)
        lines.append(f"| {row['label']} | {row['strategy']} | {_fmt_opt(row['reported_sharpe'])} |")

    lines.extend(_render_certificate("Certificate", cert))
    lines.extend(_render_certificate("Certificate of the audited configuration", audited_cert))

    lines.extend(["", "## Attribution", ""])
    lines.extend(_render_attribution_section("Primary response", attributions["primary"]))
    lines.extend(_render_attribution_section("Secondary response", attributions["secondary"]))

    boot_ci = audited["bootstrap_ci_95"]
    assert isinstance(boot_ci, list)
    min_trl_val = audited["min_trl_05"]
    min_trl_txt = (
        f"{min_trl_val:.1f} days ({min_trl_val / ANN_TRUE:.2f} yr)"
        if isinstance(min_trl_val, float)
        else "undefined (Sharpe <= 0)"
    )
    intrabar_map = audited["intrabar"]
    assert isinstance(intrabar_map, dict)
    iv_bounds = intrabar_map["bounds"]
    iv_bars = intrabar_map["ambiguous_bars"]
    assert isinstance(iv_bounds, dict)
    assert isinstance(iv_bars, list)

    lines.extend(
        [
            "## Audited metrics and sensitivities",
            "",
            "- Survivorship note: all audited returns below remain biased upward by survivorship.",
            f"- Selected winner: `{audited['winner']}` "
            f"({'no trades' if audited['no_trades'] else 'active'})",
            f"- Annualised Sharpe (sample): {_fmt_opt(audited['sharpe'])}",
            f"- Per-period Sharpe: {_fmt_opt(audited['sharpe_per_period'])}",
            f"- Annualised log return: {_fmt_opt(audited['ann_log_return'])}",
            f"- Total return: {_fmt_opt(audited['total_return'])}",
            f"- CAGR: {_fmt_opt(audited['cagr'])}",
            f"- Max drawdown: {_fmt_opt(audited['max_drawdown'])}",
            f"- Skewness: {_fmt_opt(audited['skew'])}; raw kurtosis: {_fmt_opt(audited['kurt'])}",
            f"- PSR(0): {_fmt_opt(audited['psr_0'])}",
            f"- MinTRL (alpha = 0.05): {min_trl_txt}",
            f"- Trial annualised Sharpe variance V: {_fmt_opt(audited['var_sr_annual'], '.6f')}",
            f"- DSR (declared N = 15): {_fmt_opt(dsr_val)}",
            f"- Stationary bootstrap 95% CI (mean block 20, B = 2000): "
            f"[{_fmt_opt(boot_ci[0])}, {_fmt_opt(boot_ci[1])}]",
            f"- Lo's eta(252): {_fmt_opt(audited['lo_eta'])} "
            f"(eta / sqrt(252) = {_fmt_opt(audited['lo_eta_ratio'])}; "
            f"Lo-adjusted Sharpe = {_fmt_opt(audited['lo_adjusted_sharpe'])})",
            f"- Intrabar ambiguous bars: {len(iv_bars)}",
            "",
            "### Intrabar bounds",
            "",
            "| Metric | Low | High |",
            "|---|---:|---:|",
        ]
    )
    for key, pair in iv_bounds.items():
        assert isinstance(pair, list)
        lines.append(f"| {key} | {_fmt_opt(pair[0])} | {_fmt_opt(pair[1])} |")

    lines.extend(
        [
            "",
            "### DSR sensitivity",
            "",
            "| N definition | N_eff | V multiplier | DSR |",
            "|---|---:|---:|---:|",
        ]
    )
    dsr_rows = audited["dsr_sensitivity"]
    assert isinstance(dsr_rows, list)
    for row in dsr_rows:
        assert isinstance(row, dict)
        lines.append(
            f"| {row['n_trials_label']} | {_fmt_opt(row['n_trials'], '.3f')} | "
            f"{_fmt_opt(row['v_multiplier'], '.2f')} | {_fmt_opt(row['dsr'])} |"
        )

    lines.extend(
        [
            "",
            "### PBO sensitivity (CSCV)",
            "",
            "| S | Trimmed rows | Active strategies | Combinations | PBO | Note |",
            "|---:|---:|---:|---:|---:|---|",
        ]
    )
    pbo_map = audited["pbo"]
    assert isinstance(pbo_map, dict)
    for s in PBO_S_GRID:
        entry = pbo_map[str(s)]
        assert isinstance(entry, dict)
        note = "" if entry["note"] is None else str(entry["note"])
        lines.append(
            f"| {entry['s']} | {entry['trimmed_rows']} | {entry['n_strategies']} | "
            f"{_fmt_opt(entry['n_combinations'], 'd')} | {_fmt_opt(entry['pbo'])} | {note} |"
        )

    lines.extend(
        [
            "",
            "### Risk-free rate sensitivity",
            "",
            "| Annual rf | Audited Sharpe | Annualised log return | Status |",
            "|---:|---:|---:|---|",
        ]
    )
    rf_rows = audited["rf_sensitivity"]
    assert isinstance(rf_rows, list)
    for row in rf_rows:
        assert isinstance(row, dict)
        status = "no trades" if row["no_trades"] else "ok"
        lines.append(
            f"| {float(row['rf']) * 100:.2f}% | {_fmt_opt(row['sharpe'])} | "
            f"{_fmt_opt(row['ann_log_return'])} | {status} |"
        )

    lines.extend(
        [
            "",
            "### Audited grid (all 15 variants)",
            "",
            "| Variant | Strategy | Audited Sharpe | Annualised log return | Status |",
            "|---|---|---:|---:|---|",
        ]
    )
    aud_grid = audited["grid"]
    assert isinstance(aud_grid, list)
    for row in aud_grid:
        assert isinstance(row, dict)
        lines.append(
            f"| {row['label']} | {row['strategy']} | {_fmt_opt(row['sharpe'])} | "
            f"{_fmt_opt(row['ann_log_return'])} | {row['status']} |"
        )

    dropped = calendar["dropped_dates"]
    missing = calendar["missing_by_date"]
    assert isinstance(dropped, list)
    assert isinstance(missing, dict)
    lines.extend(
        [
            "",
            "## Calendar",
            "",
            f"- Common trading days: {calendar['n_dates']} "
            f"({calendar['start']} to {calendar['end']})",
            "- Dates dropped because not every traded series has them: "
            f"{calendar['dropped_count']}",
        ]
    )
    for d in dropped:
        syms = missing.get(d, [])
        syms_txt = ", ".join(syms) if isinstance(syms, list) else ""
        lines.append(f"  - {d} (missing: {syms_txt})")
    if calendar["index_symbol"] is not None:
        lines.append(
            f"- Index `{calendar['index_symbol']}` gaps carried forward: "
            f"{calendar['index_carried_forward_count']}"
        )

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Survivorship: the universe consists of today's large caps chosen with hindsight, "
            "biasing all returns upward.",
            "- Constant risk-free rate: 6.5% default with 5.0% and 8.0% sensitivity; the 91-day "
            "T-bill series is not used.",
            "- Daily bars only: intraday stop/target ordering is not observed and is bounded by "
            "the intrabar interval.",
            "- Market microstructure omitted: no opening/closing auctions, circuit limits, or "
            "T+1 settlement mechanics.",
            "",
        ]
    )
    return "\n".join(lines)


def run(
    manifest: Path,
    out_dir: Path,
    *,
    r: int = 32,
    seed: int = 0,
    rf: float = DEFAULT_RF,
    commit: str | None = None,
    sweep: int | None = SWEEP_BARS,
) -> dict[str, object]:
    """Execute the full pre-registered case study and write results.json, report.md, waterfall.

    ``sweep`` is the number of bars F-sweep tests in each certificate (None for all of them).
    """
    raw_market = load(manifest)
    market = with_constant_rf(raw_market, annual=rf)

    # (a) Naive grid: select highest reported Sharpe; ties keep first in GRID order.
    naive_rows: list[dict[str, object]] = []
    winner_idx = 0
    best_sr = -math.inf
    winner_naive_rec: RunRecord | None = None
    for idx, (label, strategy) in enumerate(GRID):
        rec = make_backtest(strategy, NAIVE, NAIVE_COSTS)(market)
        sr = rec.metrics.sharpe
        naive_rows.append(
            {
                "label": label,
                "strategy": strategy.name,
                "reported_sharpe": _finite_or_none(sr),
            }
        )
        if math.isfinite(sr) and (winner_naive_rec is None or sr > best_sr):
            best_sr = sr
            winner_idx = idx
            winner_naive_rec = rec

    winner_label, winner_strategy = GRID[winner_idx]
    if winner_naive_rec is None:
        winner_naive_rec = make_backtest(winner_strategy, NAIVE, NAIVE_COSTS)(market)

    # (b) Certify the naive winner.
    winner_naive_bt = make_backtest(winner_strategy, NAIVE, NAIVE_COSTS)
    # Held to the dated fee schedule, so the certificate can see the COSTS defect too.
    cert = certify(winner_naive_bt, market, r=r, seed=seed, costs=AUDITED_COSTS, sweep=sweep)
    audited_cert = certify(
        make_backtest(winner_strategy, AUDITED, AUDITED_COSTS),
        market,
        r=r,
        seed=seed,
        costs=AUDITED_COSTS,
        sweep=sweep,
    )

    # (c) 2^6 factorial and Shapley attribution on the winner (base = audited).
    attributions = run_attribution(market, winner_strategy, factors=NAIVE_FACTORS)
    primary_attr = attributions["primary"]
    secondary_attr = attributions["secondary"]
    attr_computable = (
        primary_attr.attribution is not None and secondary_attr.attribution is not None
    )

    # (d) Audited grid: all 15 variants, excess returns recomputed from each ledger.
    audited_rows: list[dict[str, object]] = []
    excess_cols: list[NDArray[np.float64]] = []
    active_mask: list[bool] = []
    trial_srs: list[float] = []
    winner_rec: RunRecord | None = None
    winner_excess: NDArray[np.float64] | None = None
    winner_sr_ann = 0.0
    winner_sr_per = 0.0
    winner_no_trades = True

    for idx, (label, strategy) in enumerate(GRID):
        rec = make_backtest(strategy, AUDITED, AUDITED_COSTS)(market)
        excess = _daily_excess_returns(rec, rf)
        sr_ann, sr_per, no_trades = _audited_sharpe(excess)
        log_ret = _finite_or_none(ann_log_return(rec))
        excess_cols.append(excess)
        active_mask.append(not no_trades)
        trial_srs.append(sr_ann)
        audited_rows.append(
            {
                "label": label,
                "strategy": strategy.name,
                "sharpe": sr_ann,
                "ann_log_return": log_ret,
                "status": "no trades" if no_trades else "ok",
            }
        )
        if idx == winner_idx:
            winner_rec = rec
            winner_excess = excess
            winner_sr_ann = sr_ann
            winner_sr_per = sr_per
            winner_no_trades = no_trades

    assert winner_rec is not None and winner_excess is not None
    recomp = recompute_metrics(winner_rec, market)
    skew, kurt = _skew_and_raw_kurtosis(winner_excess)
    n_obs = int(winner_excess.size)
    psr_val = psr(winner_sr_per, 0.0, n_obs, skew, kurt)
    min_trl_val = (
        min_trl(winner_sr_per, 0.0, skew, kurt, alpha=MIN_TRL_ALPHA)
        if winner_sr_per > 0.0
        else None
    )

    var_sr_annual = float(np.var(np.asarray(trial_srs, dtype=np.float64), ddof=1))
    dsr_val = dsr(
        sr_annual=winner_sr_ann,
        n=n_obs,
        skew=skew,
        kurt=kurt,
        n_trials=float(len(GRID)),
        var_sr_annual=var_sr_annual,
        periods_per_year=ANN_TRUE,
    )
    corr = _correlation_matrix(excess_cols, active_mask)
    dsr_sens = dsr_sensitivity(
        sr_annual=winner_sr_ann,
        n=n_obs,
        skew=skew,
        kurt=kurt,
        n_trials_declared=float(len(GRID)),
        var_sr_annual=var_sr_annual,
        corr=corr,
        periods_per_year=ANN_TRUE,
    )

    # The preregistration fixes PBO over all 15 audited series; a variant that never
    # trades is a legitimate trial (Sharpe 0 in every split), not one to drop.
    pbo_map = _pbo_grid(excess_cols, [True] * len(excess_cols))
    pbo_s10_raw = pbo_map[str(PBO_S_PRIMARY)]["pbo"]
    pbo_s10 = float(pbo_s10_raw) if isinstance(pbo_s10_raw, float) else None

    if winner_no_trades:
        boot_ci = (0.0, 0.0)
    else:
        boot_ci = stationary_bootstrap_ci(
            winner_excess,
            _boot_sharpe,
            mean_block=BOOTSTRAP_MEAN_BLOCK,
            b=BOOTSTRAP_REPLICATES,
            alpha=0.05,
            seed=seed,
        )

    eta, eta_ratio, lo_sr = _lo_diagnostics(winner_excess, q=int(ANN_TRUE))
    iv = intrabar.interval(
        lambda cfg: make_backtest(winner_strategy, cfg, AUDITED_COSTS), AUDITED, market
    )

    # (e) Risk-free rate sensitivity at 0.05, rf, and 0.08.
    rf_rates = sorted({rf, *RF_SENSITIVITY_EXTRA})
    rf_sens: list[dict[str, object]] = []
    for rate in rf_rates:
        m_rf = with_constant_rf(raw_market, annual=rate)
        rec_rf = make_backtest(winner_strategy, AUDITED, AUDITED_COSTS)(m_rf)
        ex_rf = _daily_excess_returns(rec_rf, rate)
        sr_rf, _, nt_rf = _audited_sharpe(ex_rf)
        rf_sens.append(
            {
                "rf": rate,
                "sharpe": sr_rf,
                "ann_log_return": _finite_or_none(ann_log_return(rec_rf)),
                "no_trades": nt_rf,
            }
        )

    # (f) Verdict and (g) Calendar note.
    verdict = verdict_for(dsr_val, pbo_s10)
    calendar = _calendar_note(manifest, market)

    # (h) Assemble payload and write results.json, report.md, waterfall.svg.
    payload: dict[str, object] = {
        "inputs": {
            "manifest_path": str(manifest),
            "manifest_sha256": sha256(manifest),
            "commit": commit,
            "r": r,
            "sweep": sweep,
            "seed": seed,
            "rf": rf,
            "symbols": list(market.symbols),
            "n_bars": len(market),
            "n_trials": len(GRID),
        },
        "verdict": verdict,
        "naive": {
            "winner": winner_label,
            "winner_strategy": winner_strategy.name,
            "reported_sharpe": _finite_or_none(winner_naive_rec.metrics.sharpe),
            "ann_log_return": _finite_or_none(ann_log_return(winner_naive_rec)),
            "grid": naive_rows,
        },
        "certificate": _serialize_certificate(cert),
        "audited_certificate": _serialize_certificate(audited_cert),
        "attribution": {
            "computable": attr_computable,
            "status": "ok" if attr_computable else "not computable",
            "factors": [f.name for f in NAIVE_FACTORS],
            "primary": _serialize_response_attribution(primary_attr),
            "secondary": _serialize_response_attribution(secondary_attr),
        },
        "audited": {
            "winner": winner_label,
            "no_trades": winner_no_trades,
            "sharpe": winner_sr_ann,
            "sharpe_per_period": winner_sr_per,
            "ann_log_return": _finite_or_none(ann_log_return(winner_rec)),
            "total_return": _finite_or_none(recomp["total_return"]),
            "cagr": _finite_or_none(recomp["cagr"]),
            "max_drawdown": _finite_or_none(recomp["max_drawdown"]),
            "skew": skew,
            "kurt": kurt,
            "psr_0": psr_val,
            "min_trl_05": min_trl_val,
            "var_sr_annual": var_sr_annual,
            "dsr_declared": dsr_val,
            "dsr_sensitivity": [
                {
                    "n_trials_label": row.n_trials_label,
                    "n_trials": row.n_trials,
                    "v_multiplier": row.v_multiplier,
                    "dsr": row.dsr,
                }
                for row in dsr_sens
            ],
            "pbo_s10": pbo_s10,
            "pbo": pbo_map,
            "bootstrap_ci_95": [boot_ci[0], boot_ci[1]],
            "lo_eta": eta,
            "lo_eta_ratio": eta_ratio,
            "lo_adjusted_sharpe": lo_sr,
            "intrabar": _serialize_intrabar(iv),
            "rf_sensitivity": rf_sens,
            "grid": audited_rows,
        },
        "calendar": calendar,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(
        _render_report(payload, cert, audited_cert, attributions), encoding="utf-8"
    )
    (out_dir / "waterfall.svg").write_text(
        render_waterfall_svg(primary_attr, winner_label), encoding="utf-8"
    )
    (out_dir / "headline.svg").write_text(render_headline_svg(primary_attr), encoding="utf-8")
    return payload
