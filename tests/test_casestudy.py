"""Tests for the pre-registered case-study pipeline and its CLI subcommand."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import re
from collections.abc import Sequence
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from btforensics import casestudy
from btforensics.attribution.factorial import FactorialTable, Setup
from btforensics.cli import main
from btforensics.costs.models import BrokerageOnly, IndiaDelivery
from btforensics.data.loader import sha256
from btforensics.data.market import CLOSE_MIN, AuxSeries, Market
from btforensics.data.synthetic import gbm, with_split_and_dividend
from btforensics.engine.config import ExecutionConfig
from btforensics.engine.fixtures import SYMBOLS, fixture_gbm, fixture_split
from btforensics.engine.strategies import MACrossover, Momentum12_1, RSIReversion
from btforensics.engine.strategy import Strategy


def _write_synthetic_manifest(
    root: Path,
    market: Market,
    *,
    extra_aaa_day: bool = False,
    with_index: bool = False,
) -> Path:
    """Serialize a synthetic Market into CSVs and a manifest accepted by data.loader.load."""
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, dict[str, object]] = {}
    by_symbol: dict[str, str] = {}

    for sym in market.symbols:
        rel = f"raw/{sym}.csv"
        by_symbol[sym] = rel
        bars = market.bars_of(sym)
        csv_path = root / rel
        with csv_path.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["date", "open", "high", "low", "close", "volume"])
            for i, d in enumerate(market.dates):
                writer.writerow(
                    [
                        d.isoformat(),
                        repr(bars.open[i]),
                        repr(bars.high[i]),
                        repr(bars.low[i]),
                        repr(bars.close[i]),
                        repr(bars.volume[i]),
                    ]
                )
            if extra_aaa_day and sym == market.symbols[0]:
                extra_day = market.dates[-1] + timedelta(days=1)
                if extra_day.weekday() >= 5:
                    extra_day += timedelta(days=7 - extra_day.weekday())
                last = len(market) - 1
                writer.writerow(
                    [
                        extra_day.isoformat(),
                        repr(bars.open[last]),
                        repr(bars.high[last]),
                        repr(bars.low[last]),
                        repr(bars.close[last]),
                        repr(bars.volume[last]),
                    ]
                )
        files_meta[rel] = {"sha256": sha256(csv_path)}

    index_sym: str | None = None
    if with_index:
        index_sym = "IDX"
        rel = "raw/IDX.csv"
        by_symbol[index_sym] = rel
        bars = market.bars_of(market.symbols[0])
        csv_path = root / rel
        with csv_path.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["date", "open", "high", "low", "close", "volume"])
            for i, d in enumerate(market.dates):
                if i == 5:
                    continue  # one index gap to exercise carry-forward
                writer.writerow(
                    [
                        d.isoformat(),
                        repr(bars.open[i]),
                        repr(bars.high[i]),
                        repr(bars.low[i]),
                        repr(bars.close[i]),
                        repr(bars.volume[i]),
                    ]
                )
        files_meta[rel] = {"sha256": sha256(csv_path)}

    actions_rel = "raw/actions.csv"
    actions_path = root / actions_rel
    with actions_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["symbol", "kind", "date", "value"])
        for a in market.actions:
            ex_day = market.dates[a.ex_index].isoformat()
            writer.writerow([a.symbol, a.kind, ex_day, repr(a.value)])
    files_meta[actions_rel] = {"sha256": sha256(actions_path)}

    manifest: dict[str, object] = {
        "symbols": list(market.symbols),
        "by_symbol": by_symbol,
        "actions": actions_rel,
        "files": files_meta,
    }
    if index_sym is not None:
        manifest["index"] = index_sym
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def test_naive_factors_order_and_field_for_field_config() -> None:
    names = [f.name for f in casestudy.NAIVE_FACTORS]
    assert names == ["T3", "T5", "T6", "X1", "COSTS", "M1"]

    strategy = MACrossover(5, 50)
    setup = Setup(strategy=strategy, cfg=casestudy.AUDITED, costs=IndiaDelivery())
    for factor in casestudy.NAIVE_FACTORS:
        setup = factor.apply(setup)

    expected_cfg = ExecutionConfig(
        stop_pct=0.05,
        target_pct=0.10,
        zscore="full_sample",
        adjustment="full_sample_back",
        rf_from="auction_date",
        stop_fill="at_stop",
        ann_factor=365.0,
    )
    assert setup.cfg == expected_cfg
    assert setup.cfg == casestudy.NAIVE
    assert dataclasses.asdict(setup.cfg) == dataclasses.asdict(expected_cfg)
    assert setup.cfg.fill_series == "raw"  # X3 is deliberately excluded
    assert setup.costs == BrokerageOnly(Decimal("20"))
    assert casestudy.naive_setup(strategy) == setup


def test_grid_has_15_unique_labels_and_arms_stops() -> None:
    assert len(casestudy.GRID) == 15
    labels = [label for label, _ in casestudy.GRID]
    assert len(set(labels)) == 15
    assert labels[0] == "ma_5_50"
    assert "ma_20_200" in labels
    assert "mom_top2" in labels
    assert "mom_top3" in labels
    assert "rsi_25_50" in labels
    assert "rsi_30_60" in labels

    for _, strategy in casestudy.GRID:
        aud = casestudy.audited_setup(strategy)
        nai = casestudy.naive_setup(strategy)
        assert aud.cfg.stop_pct == 0.05
        assert aud.cfg.target_pct == 0.10
        assert nai.cfg.stop_pct == 0.05
        assert nai.cfg.target_pct == 0.10


def test_with_constant_rf_adds_one_rf_series() -> None:
    base = fixture_gbm()
    with_rf = casestudy.with_constant_rf(base, annual=0.065)
    rf_series = [a for a in with_rf.aux if a.name == "rf"]
    assert len(rf_series) == 1
    rf = rf_series[0]
    assert len(rf.values) == len(base)
    assert all(v == 0.065 for v in rf.values)
    assert rf.known_at == tuple((i, CLOSE_MIN) for i in range(len(base)))

    stamps = tuple((i, CLOSE_MIN) for i in range(len(base)))
    other_aux = AuxSeries("index_close", (1.0,) * len(base), stamps)
    with_other = dataclasses.replace(base, aux=(other_aux,))
    both = casestudy.with_constant_rf(with_other, annual=0.05)
    assert [a.name for a in both.aux] == ["index_close", "rf"]

    with pytest.raises(ValueError, match="already present"):
        casestudy.with_constant_rf(with_rf, annual=0.065)
    with pytest.raises(ValueError, match="finite"):
        casestudy.with_constant_rf(base, annual=math.nan)


def test_two_factor_attribution_exact_sum_and_m1_null_secondary() -> None:
    market = casestudy.with_constant_rf(fixture_gbm())
    subset = tuple(f for f in casestudy.NAIVE_FACTORS if f.name in ("COSTS", "M1"))
    assert [f.name for f in subset] == ["COSTS", "M1"]

    res = casestudy.run_attribution(market, MACrossover(5, 50), factors=subset)
    for key in ("primary", "secondary"):
        entry = res[key]
        assert entry.none_cells == ()
        assert entry.attribution is not None
        assert entry.phi_by_dividends is not None
        attr = entry.attribution
        total_phi = math.fsum(attr.phi.values())
        assert abs(total_phi - (attr.v_all - attr.v_none)) <= 1e-9
        for name in attr.factors:
            assert abs(attr.phi[name] - entry.phi_by_dividends[name]) <= 1e-9

    sec = res["secondary"]
    assert sec.attribution is not None
    assert sec.attribution.phi["M1"] == 0.0
    assert "M1" in sec.null_factors


def test_run_on_synthetic_manifest_produces_three_files(tmp_path: Path) -> None:
    manifest = _write_synthetic_manifest(
        tmp_path / "data", fixture_split(), extra_aaa_day=True, with_index=True
    )
    out_dir = tmp_path / "out"
    payload = casestudy.run(manifest, out_dir, r=4, seed=0, rf=0.065, commit="deadbeef", sweep=8)

    results_path = out_dir / "results.json"
    report_path = out_dir / "report.md"
    assert (out_dir / "headline.svg").read_text().startswith("<svg")
    svg_path = out_dir / "waterfall.svg"
    assert results_path.is_file()
    assert report_path.is_file()
    assert svg_path.is_file()

    loaded = json.loads(results_path.read_text())
    assert loaded == payload
    for key in ("verdict", "naive", "certificate", "attribution", "audited", "calendar", "inputs"):
        assert key in loaded

    assert loaded["verdict"] in (
        casestudy.VERDICT_EDGE,
        casestudy.VERDICT_NO_EDGE,
        casestudy.VERDICT_NOT_COMPUTABLE,
    )
    assert loaded["inputs"]["manifest_sha256"] == sha256(manifest)
    assert loaded["inputs"]["commit"] == "deadbeef"
    assert loaded["calendar"]["dropped_count"] == 1
    assert len(loaded["calendar"]["dropped_dates"]) == 1
    assert loaded["calendar"]["index_carried_forward_count"] == 1
    assert len(loaded["naive"]["grid"]) == 15
    assert len(loaded["audited"]["grid"]) == 15
    assert len(loaded["audited"]["rf_sensitivity"]) == 3

    report = report_path.read_text()
    assert report.isascii()
    for heading in (
        "## Verdict",
        "## Naive headline",
        "## Certificate",
        "## Attribution",
        "## Audited metrics and sensitivities",
        "## Calendar",
        "## Limitations",
    ):
        assert heading in report

    svg = svg_path.read_text()
    assert svg.isascii()
    assert svg.startswith("<svg ")
    assert svg.strip().endswith("</svg>")
    assert "@font-face" not in svg
    for factor in casestudy.NAIVE_FACTORS:
        assert factor.name in svg


def test_cli_missing_manifest_exits_two(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    missing = tmp_path / "no-such-manifest.json"
    out_dir = tmp_path / "out"
    code = main(["casestudy", "--manifest", str(missing), "--out", str(out_dir)])
    err = capsys.readouterr().err.strip()
    assert code == 2
    assert err != ""
    assert "\n" not in err


def test_cli_data_error_exits_two(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    manifest = _write_synthetic_manifest(tmp_path / "data", fixture_gbm())
    # Corrupt one CSV so SHA-256 verification raises DataError.
    bad_csv = tmp_path / "data" / "raw" / "AAA.csv"
    bad_csv.write_text(bad_csv.read_text() + "\n")
    code = main(["casestudy", "--manifest", str(manifest), "--out", str(tmp_path / "out")])
    err = capsys.readouterr().err.strip()
    assert code == 2
    assert err != ""
    assert "\n" not in err


def test_cli_casestudy_happy_path_and_none_cell_exits_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest = _write_synthetic_manifest(tmp_path / "data", fixture_gbm())
    out_ok = tmp_path / "ok"
    code_ok = main(
        [
            "casestudy",
            "--manifest",
            str(manifest),
            "--out",
            str(out_ok),
            "--r",
            "4",
            "--seed",
            "0",
            "--sweep",
            "8",
            "--commit",
            "1234abc",
        ]
    )
    assert code_ok == 0
    assert json.loads((out_ok / "results.json").read_text())["inputs"]["commit"] == "1234abc"

    real_run_factorial = casestudy.run_factorial

    def _with_one_none(
        market: Market,
        base: Setup,
        factors: Sequence[casestudy.Factor],
        response: casestudy.Response,
    ) -> FactorialTable:
        table = real_run_factorial(market, base, factors, response)
        patched = dict(table.values)
        patched[frozenset(("M1",))] = None
        return FactorialTable(factors=table.factors, values=patched)

    monkeypatch.setattr(casestudy, "run_factorial", _with_one_none)
    out_bad = tmp_path / "bad"
    code_bad = main(
        [
            "casestudy",
            "--manifest",
            str(manifest),
            "--out",
            str(out_bad),
            "--r",
            "4",
            "--seed",
            "0",
            "--sweep",
            "8",
        ]
    )
    assert code_bad == 1
    bad_json = json.loads((out_bad / "results.json").read_text())
    assert bad_json["attribution"]["computable"] is False
    assert bad_json["attribution"]["status"] == "not computable"
    assert ["M1"] in bad_json["attribution"]["primary"]["none_cells"]
    assert "not computable" in (out_bad / "report.md").read_text()
    assert "not computable" in (out_bad / "waterfall.svg").read_text().lower()


def test_verdict_thresholds_and_edge_cases() -> None:
    assert casestudy.verdict_for(0.9501, 0.4999) == casestudy.VERDICT_EDGE
    assert casestudy.verdict_for(0.95, 0.49) == casestudy.VERDICT_NO_EDGE
    assert casestudy.verdict_for(0.99, 0.50) == casestudy.VERDICT_NO_EDGE
    assert casestudy.verdict_for(0.99, None) == casestudy.VERDICT_NOT_COMPUTABLE
    assert casestudy.verdict_for(None, 0.1) == casestudy.VERDICT_NOT_COMPUTABLE

    zeros = np.zeros(50, dtype=np.float64)
    assert casestudy._audited_sharpe(zeros) == (0.0, 0.0, True)
    assert casestudy._skew_and_raw_kurtosis(zeros) == (0.0, 3.0)
    assert casestudy._boot_sharpe(zeros) == 0.0
    assert casestudy._lo_diagnostics(zeros, q=252) == (None, None, None)
    assert casestudy._lo_diagnostics(np.zeros(260, dtype=np.float64), q=252) == (None, None, None)
    assert casestudy._correlation_matrix([zeros, zeros], [False, False]).shape == (1, 1)
    pbo_none = casestudy._pbo_grid([zeros, zeros], [False, False])
    assert pbo_none["10"]["pbo"] is None

    with pytest.raises(SystemExit) as exc:
        main(["casestudy", "--r", "0"])
    assert exc.value.code == 2


@pytest.mark.slow
@pytest.mark.parametrize(
    "strategy",
    [MACrossover(5, 50), Momentum12_1(2), RSIReversion(30, 50)],
    ids=["ma_5_50", "mom_top2", "rsi_30_50"],
)
def test_null_factors_durable_record(strategy: Strategy) -> None:
    base = gbm(1000, SYMBOLS, seed=7)
    market = casestudy.with_constant_rf(
        with_split_and_dividend(base, "AAA", split_at=500, ratio=5.0, div_at=700, amount=2.0)
    )
    res = casestudy.run_attribution(market, strategy)
    prim = res["primary"].attribution
    sec = res["secondary"].attribution
    assert prim is not None
    assert sec is not None
    for name in ("T3", "T5", "T6"):
        assert prim.phi[name] == 0.0
        assert sec.phi[name] == 0.0
        assert name in res["primary"].null_factors
        assert name in res["secondary"].null_factors
    assert sec.phi["M1"] == 0.0
    assert "M1" in res["secondary"].null_factors
    assert prim.phi["M1"] > 0.0


@pytest.mark.parametrize(
    ("raw", "step"), [(0.253, 0.5), (0.2, 0.2), (0.21, 0.25), (1.0, 1.0), (0.07, 0.1), (30.0, 50.0)]
)
def test_waterfall_axis_steps_are_round_numbers(raw: float, step: float) -> None:
    assert casestudy._nice_step(raw) == pytest.approx(step)


def test_waterfall_axis_labels_drop_trailing_zeros() -> None:
    assert [casestudy._tick_label(v) for v in (0.0, -0.0, 0.25, 0.5, 1.0, -0.2)] == [
        "0",
        "0",
        "0.25",
        "0.5",
        "1.0",
        "-0.2",
    ]


def test_headline_chart_agrees_with_the_committed_results() -> None:
    folder = Path(__file__).parent.parent / "reports" / "case-study"
    primary = json.loads((folder / "results.json").read_text())["attribution"]["primary"]
    phi = {name: primary["phi"][name] for name in casestudy.HEADLINE_LABELS}
    attribution = SimpleNamespace(
        factors=tuple(phi), phi=phi, v_none=primary["v_none"], v_all=primary["v_all"]
    )
    svg = casestudy.render_headline_svg(cast(Any, SimpleNamespace(attribution=attribution)))
    assert svg == (folder / "headline.svg").read_text()

    printed = [float(v) for v in re.findall(r">([+-]?\d\.\d\d)</text>", svg)]
    reported, *steps, audited = printed
    assert steps == sorted(steps)
    assert round(reported + sum(steps), 2) == audited
    # A bug that did nothing gets no bar, only the count under the chart.
    assert "planted bugs. The other 3 did not" in svg
    assert casestudy.HEADLINE_LABELS["T5"] not in svg
