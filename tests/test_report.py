"""Tests for ``btf certify`` and the model-validation report generator."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from btforensics.cli import main
from btforensics.costs import FlatBps
from btforensics.data import Market
from btforensics.engine import REFERENCE, ExecutionConfig, ZMeanReversion, make_backtest
from btforensics.engine.record import LedgerRow, Metrics, RunRecord
from btforensics.integrity import ProbeResult
from btforensics.report import (
    CertifyInputError,
    certify_target,
    finding_severity,
    severity_for_name,
    should_fail,
)

NOT_CALLABLE = 42


def clean_bt(market: Market) -> RunRecord:
    """Reference C0 control backtest."""
    return make_backtest(ZMeanReversion(), REFERENCE, initial_cash=1_000_000.0)(market)


def leak_t4_bt(market: Market) -> RunRecord:
    """Catalogue row T4: decide at close, fill at the same open."""
    return make_backtest(
        ZMeanReversion(),
        ExecutionConfig(fill_timing="same_open"),
        initial_cash=1_000_000.0,
    )(market)


def major_m1_bt(market: Market) -> RunRecord:
    """Catalogue row M1: wrong annualisation factor (365 instead of 252)."""
    return make_backtest(
        ZMeanReversion(),
        ExecutionConfig(ann_factor=365.0),
        initial_cash=1_000_000.0,
    )(market)


def no_trade_bt(market: Market) -> RunRecord:
    """Flat all-cash run with zero fills, yielding NO-EVIDENCE findings only."""
    cash = 1_000_000.0
    ledger = tuple(
        LedgerRow(bar=i, cash=cash, positions=(), equity=cash) for i in range(len(market))
    )
    metrics = Metrics(
        total_return=0.0,
        cagr=0.0,
        sharpe=0.0,
        max_drawdown=0.0,
        ann_factor=252.0,
    )
    return RunRecord(
        decisions=(),
        fills=(),
        ledger=ledger,
        metrics=metrics,
        initial_cash=cash,
        leverage_allowed=False,
        slippage_bps=0.0,
        dividends=(),
        interest=(),
    )


def empty_ledger_bt(market: Market) -> RunRecord:
    """Degenerate empty-ledger run to check report robustness."""
    del market
    metrics = Metrics(
        total_return=float("nan"),
        cagr=0.0,
        sharpe=0.0,
        max_drawdown=0.0,
        ann_factor=252.0,
    )
    return RunRecord(
        decisions=(),
        fills=(),
        ledger=(),
        metrics=metrics,
        initial_cash=1_000_000.0,
        leverage_allowed=False,
        slippage_bps=0.0,
        dividends=(),
        interest=(),
    )


def bad_return_bt(market: Market) -> object:
    """Target that returns the wrong type instead of RunRecord."""
    del market
    return "not-a-run-record"


RUNS = 0


def drifting_bt(market: Market) -> RunRecord:
    """Keeps state between runs, so no two records agree."""
    global RUNS
    RUNS += 1
    rec = clean_bt(market)
    return replace(rec, metrics=replace(rec.metrics, sharpe=float(RUNS)))


def raising_bt(market: Market) -> RunRecord:
    raise RuntimeError("no data for\n2024")


def free_bt(market: Market) -> RunRecord:
    """Catalogue row R9: the clean engine, charging nothing."""
    return make_backtest(ZMeanReversion(), costs=FlatBps(0.0))(market)


def ddof1_bt(market: Market) -> RunRecord:
    """Catalogue row C4: a sample-sd Sharpe, a convention the certifier accepts."""
    return make_backtest(ZMeanReversion(), ExecutionConfig(sharpe_ddof=1))(market)


def _write_manifest(root: Path, *, corrupt_hash: bool = False) -> tuple[Path, dict[str, str]]:
    """Create a tiny valid (or hash-corrupted) raw manifest in ``root``."""
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_body = (
        "date,open,high,low,close,volume\n"
        "2024-01-01,100.0,105.0,99.0,102.0,10000\n"
        "2024-01-02,102.0,106.0,101.0,104.0,12000\n"
        "2024-01-03,104.0,108.0,103.0,107.0,11000\n"
        "2024-01-04,107.0,110.0,105.0,106.0,13000\n"
        "2024-01-05,106.0,109.0,104.0,108.0,14000\n"
    )
    aaa = raw_dir / "AAA.csv"
    bbb = raw_dir / "BBB.csv"
    actions = raw_dir / "actions.csv"
    aaa.write_text(csv_body, encoding="utf-8")
    bbb.write_text(csv_body, encoding="utf-8")
    actions.write_text("symbol,kind,date,value\n", encoding="utf-8")
    hashes = {
        "raw/AAA.csv": hashlib.sha256(aaa.read_bytes()).hexdigest(),
        "raw/BBB.csv": hashlib.sha256(bbb.read_bytes()).hexdigest(),
        "raw/actions.csv": hashlib.sha256(actions.read_bytes()).hexdigest(),
    }
    manifest_files = {
        name: {"sha256": ("0" * 64 if corrupt_hash and name == "raw/AAA.csv" else digest)}
        for name, digest in hashes.items()
    }
    manifest = {
        "actions": "raw/actions.csv",
        "by_symbol": {"AAA": "raw/AAA.csv", "BBB": "raw/BBB.csv"},
        "files": manifest_files,
        "symbols": ["AAA", "BBB"],
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path, hashes


def test_certify_clean_reference_c0(tmp_path: Path) -> None:
    target = f"{__name__}:clean_bt"
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    code = main(
        [
            "certify",
            target,
            "--market",
            "fixture_gbm",
            "--out",
            str(out1),
            "--r",
            "16",
            "--seed",
            "0",
            "--sweep",
            "20",
            "--commit",
            "deadbeef",
        ]
    )
    assert code == 0

    findings_path = out1 / "findings.json"
    evidence_path = out1 / "evidence.json"
    report_path = out1 / "report.md"
    assert findings_path.is_file()
    assert evidence_path.is_file()
    assert report_path.is_file()

    findings = json.loads(findings_path.read_text(encoding="utf-8"))
    assert isinstance(findings, list)
    assert all(f["severity"] == "Minor" for f in findings)
    assert findings == []

    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert evidence["target"] == target
    assert evidence["market"] == "fixture_gbm"
    assert evidence["r"] == 16
    assert evidence["seed"] == 0
    assert evidence["commit"] == "deadbeef"
    assert isinstance(evidence["python_version"], str)
    assert isinstance(evidence["platform"], str)
    assert isinstance(evidence["btforensics_version"], str)
    assert "F-future" in evidence["results"]
    assert set(evidence["results"]["F-future"]) == {"samples", "live", "detected", "errors", "ci"}

    md = report_path.read_text(encoding="utf-8")
    assert md.isascii()
    assert "\u2014" not in md
    assert "No causality or ledger defect found at r=16" in md
    assert "Overall verdict: PASS." in md
    assert "Rs " in md

    headings = [
        "## 1. Executive opinion",
        "## 2. Scope",
        "## 3. Findings log",
        "## 4. Detection power",
        "## 5. Ledger reconciliation",
        "## 6. Reported metrics vs recomputed",
        "## 7. What daily data cannot tell you",
        "## 8. Reproducibility stamp",
    ]
    positions = [md.index(h) for h in headings]
    assert positions == sorted(positions)

    for phrase in (
        "intrabar order of stop and target",
        "auction and circuit mechanics",
        "partial fills and queue position",
        "latency",
        "settlement",
        "no evidence of a leak at this power",
    ):
        assert phrase in md.lower()

    # Deterministic output for fixed inputs
    code2 = main(
        [
            "certify",
            target,
            "--market",
            "fixture_gbm",
            "--out",
            str(out2),
            "--r",
            "16",
            "--seed",
            "0",
            "--sweep",
            "20",
            "--commit",
            "deadbeef",
        ]
    )
    assert code2 == 0
    assert (out2 / "findings.json").read_text(encoding="utf-8") == findings_path.read_text(
        encoding="utf-8"
    )
    assert (out2 / "evidence.json").read_text(encoding="utf-8") == evidence_path.read_text(
        encoding="utf-8"
    )
    assert (out2 / "report.md").read_text(encoding="utf-8") == md


def test_certify_leak_t4_same_open(tmp_path: Path) -> None:
    target = f"{__name__}:leak_t4_bt"
    out = tmp_path / "t4"
    code = main(
        [
            "certify",
            target,
            "--market",
            "fixture_gbm",
            "--out",
            str(out),
            "--r",
            "16",
            "--seed",
            "0",
            "--sweep",
            "20",
        ]
    )
    assert code == 1

    findings = json.loads((out / "findings.json").read_text(encoding="utf-8"))
    samebar = [f for f in findings if f["result"] == "F-samebar"]
    assert len(samebar) == 1
    assert samebar[0]["severity"] == "Critical"
    assert samebar[0]["verdict"] == "FAIL"
    assert isinstance(samebar[0]["first_bar"], int)
    assert set(samebar[0]) == {"id", "result", "severity", "verdict", "first_bar", "detail"}

    md = (out / "report.md").read_text(encoding="utf-8")
    assert "2 Critical, 0 Major findings" in md  # F-samebar and F-sweep
    assert "Overall verdict: FAIL." in md


def test_certify_major_finding_respects_fail_on(tmp_path: Path) -> None:
    target = f"{__name__}:major_m1_bt"
    out_default = tmp_path / "m1_crit"
    out_major = tmp_path / "m1_major"

    code_crit = main(
        [
            "certify",
            target,
            "--market",
            "fixture_gbm",
            "--out",
            str(out_default),
            "--r",
            "4",
            "--seed",
            "0",
            "--sweep",
            "20",
            "--fail-on",
            "critical",
        ]
    )
    assert code_crit == 0

    code_major = main(
        [
            "certify",
            target,
            "--market",
            "fixture_gbm",
            "--out",
            str(out_major),
            "--r",
            "4",
            "--seed",
            "0",
            "--sweep",
            "20",
        ]
    )
    assert code_major == 1

    findings = json.loads((out_major / "findings.json").read_text(encoding="utf-8"))
    recomp = [f for f in findings if f["result"] == "M-recompute"]
    assert len(recomp) == 1
    assert recomp[0]["severity"] == "Major"


@pytest.mark.parametrize(
    "bad_target",
    [
        "no_such_module_xyz.sub:fn",
        "btforensics.engine.fixtures:no_such_attribute",
        f"{__name__}:NOT_CALLABLE",
        "no_colon_here",
        "btforensics.engine.fixtures:",
        ":clean_bt",
        f"{__name__}:a..b",
    ],
)
def test_bad_target_exits_two_with_one_stderr_line(
    bad_target: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "certify",
            bad_target,
            "--market",
            "fixture_gbm",
            "--out",
            str(tmp_path / "out"),
            "--r",
            "2",
        ]
    )
    err = capsys.readouterr().err
    assert code == 2
    assert len(err.splitlines()) == 1
    assert "Traceback" not in err


def test_unknown_market_and_missing_manifest_exit_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = f"{__name__}:clean_bt"
    for market in (
        "unknown_fixture",
        "fixture_nonexistent",
        str(tmp_path / "missing_manifest.json"),
    ):
        code = main(
            [
                "certify",
                target,
                "--market",
                market,
                "--out",
                str(tmp_path / "out"),
                "--r",
                "2",
            ]
        )
        err = capsys.readouterr().err
        assert code == 2
        assert len(err.splitlines()) == 1
        assert "Traceback" not in err


def test_corrupt_manifest_data_error_exits_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path, _ = _write_manifest(tmp_path / "data", corrupt_hash=True)
    code = main(
        [
            "certify",
            f"{__name__}:no_trade_bt",
            "--market",
            str(manifest_path),
            "--out",
            str(tmp_path / "out"),
            "--r",
            "2",
        ]
    )
    err = capsys.readouterr().err
    assert code == 2
    assert len(err.splitlines()) == 1
    assert "Traceback" not in err


def test_bad_r_exits_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "certify",
            f"{__name__}:no_trade_bt",
            "--market",
            "fixture_gbm",
            "--out",
            str(tmp_path / "out"),
            "--r",
            "0",
        ]
    )
    err = capsys.readouterr().err
    assert code == 2
    assert len(err.splitlines()) == 1


def test_valid_manifest_records_file_hashes(tmp_path: Path) -> None:
    manifest_path, expected_hashes = _write_manifest(tmp_path / "data")
    out = tmp_path / "out"
    code = main(
        [
            "certify",
            f"{__name__}:no_trade_bt",
            "--market",
            str(manifest_path),
            "--out",
            str(out),
            "--r",
            "2",
        ]
    )
    assert code == 0

    evidence = json.loads((out / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["market"] == {
        "manifest": str(manifest_path),
        "files": expected_hashes,
    }
    md = (out / "report.md").read_text(encoding="utf-8")
    for name, digest in expected_hashes.items():
        assert name in md
        assert digest in md


def test_fail_on_minor_turns_no_evidence_into_exit_one(tmp_path: Path) -> None:
    target = f"{__name__}:no_trade_bt"
    out_crit = tmp_path / "crit"
    out_minor = tmp_path / "minor"

    code_crit = main(
        [
            "certify",
            target,
            "--market",
            "fixture_gbm",
            "--out",
            str(out_crit),
            "--r",
            "2",
            "--seed",
            "0",
            "--sweep",
            "20",
        ]
    )
    assert code_crit == 0
    findings = json.loads((out_crit / "findings.json").read_text(encoding="utf-8"))
    assert findings
    assert all(f["severity"] == "Minor" and f["verdict"] == "NO-EVIDENCE" for f in findings)

    md = (out_crit / "report.md").read_text(encoding="utf-8")
    assert "### Untested (NO-EVIDENCE)" in md
    assert "no baseline fill before the end" in md
    assert "Overall verdict: NO-EVIDENCE." in md

    code_minor = main(
        [
            "certify",
            target,
            "--market",
            "fixture_gbm",
            "--out",
            str(out_minor),
            "--r",
            "2",
            "--seed",
            "0",
            "--sweep",
            "20",
            "--fail-on",
            "minor",
        ]
    )
    assert code_minor == 1


def test_severity_table_and_unknown_name_is_critical() -> None:
    for name in (
        "F-future",
        "F-truncate",
        "F-samebar",
        "F-aux",
        "F-actions",
        "F-custom",
        "L1-cash",
        "L3-solvency",
        "L5-position",
        "D-declared",
        "L-equity",
        "L-other",
        "unknown-probe",
        "Z99",
    ):
        assert severity_for_name(name) == "Critical", name

    for name in ("L2-fees", "L4-range", "L6-adverse", "L7-income", "M-recompute"):
        assert severity_for_name(name) == "Major", name

    fail_unknown = ProbeResult("X-mystery", 1, 1, 1, 0, "FAIL", 0, "bad", (0.0, 1.0))
    no_ev = ProbeResult("F-future", 0, 0, 0, 0, "NO-EVIDENCE", None, "none", None)
    passed = ProbeResult("F-future", 4, 4, 0, 0, "PASS", None, "ok", (0.0, 0.6))
    na = ProbeResult("F-aux", 0, 0, 0, 0, "N/A", None, "absent", None)

    assert finding_severity(fail_unknown) == "Critical"
    assert finding_severity(no_ev) == "Minor"
    assert finding_severity(passed) is None
    assert finding_severity(na) is None
    assert not should_fail([], "minor")


def test_report_date_and_empty_ledger_and_bad_return() -> None:
    bundle = certify_target(
        f"{__name__}:empty_ledger_bt",
        "fixture_gbm",
        r=2,
        seed=0,
        report_date="2026-12-18",
    )
    assert "Date: 2026-12-18" in bundle.markdown
    assert "- date: 2026-12-18" in bundle.markdown

    with pytest.raises(CertifyInputError, match="expected RunRecord"):
        certify_target(f"{__name__}:bad_return_bt", "fixture_gbm", r=2, seed=0)


# ---------------------------------------------------------------- what the exit code means


def _certify(target: str, out: Path, *extra: str) -> int:
    name = f"{__name__}:{target}"
    argv = ["certify", name, "--market", "fixture_gbm", "--out", str(out), "--r", "2"]
    return main([*argv, "--sweep", "4", *extra])


@pytest.mark.parametrize(
    ("target", "words"),
    [("raising_bt", "raised RuntimeError"), ("drifting_bt", "fix the random seed")],
)
def test_a_target_that_cannot_be_judged_exits_two_not_one(
    target: str, words: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exit 1 means FAIL. A crash or a non-repeatable run is not a verdict on the backtest."""
    assert _certify(target, tmp_path / "out") == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and words in err and err.count("\n") == 1
    assert not (tmp_path / "out").exists()


def test_the_verdict_is_printed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _certify("major_m1_bt", tmp_path / "m1") == 1
    assert capsys.readouterr().out.startswith("btf certify: FAIL (M-recompute); ")


def test_costs_flag_turns_missing_fees_into_a_failure(tmp_path: Path) -> None:
    assert _certify("free_bt", tmp_path / "plain") == 0
    plain = (tmp_path / "plain" / "report.md").read_text(encoding="utf-8")
    assert "This backtest charges no fees." in plain
    assert "Fee levels were not checked against a schedule" in plain
    assert _certify("free_bt", tmp_path / "held", "--costs", "nse-delivery") == 1
    findings = json.loads((tmp_path / "held" / "findings.json").read_text(encoding="utf-8"))
    assert [f["result"] for f in findings if f["verdict"] == "FAIL"] == ["L2-fees"]
    assert _certify("clean_bt", tmp_path / "clean", "--costs", "nse-delivery") == 0
    clean = (tmp_path / "clean" / "report.md").read_text(encoding="utf-8")
    assert "Fee levels were not checked" not in clean
    assert "- Cost schedule: nse-delivery" in clean


def test_metric_table_agrees_with_the_verdict_on_accepted_conventions(tmp_path: Path) -> None:
    assert _certify("ddof1_bt", tmp_path / "out") == 0
    md = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    section = md.split("## 6. Reported metrics vs recomputed")[1].split("## 7.")[0]
    assert "| NO |" not in section
    assert "| sharpe |" in section


def test_report_states_what_a_pass_can_miss(tmp_path: Path) -> None:
    assert _certify("clean_bt", tmp_path / "out", "--r", "32") == 0
    md = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "| leak shows on | r = 32 | r = 128 |" in md
    assert "| 1% of bars | 72.5% | 27.6% |" in md
    assert "| 10% of bars | 3.4% | 0.0% |" in md
    assert "F-sweep tested 4 of 300 bars." in md


def test_report_says_how_far_the_sweep_went(tmp_path: Path) -> None:
    assert _certify("clean_bt", tmp_path / "off", "--sweep", "0") == 0
    assert "F-sweep did not run" in (tmp_path / "off" / "report.md").read_text(encoding="utf-8")
    assert _certify("clean_bt", tmp_path / "all", "--sweep", "300") == 0
    md = (tmp_path / "all" / "report.md").read_text(encoding="utf-8")
    assert "F-sweep tested all 300 bars" in md


def test_a_negative_sweep_exits_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _certify("clean_bt", tmp_path / "out", "--sweep", "-1") == 2
    assert "--sweep must be 0 or more" in capsys.readouterr().err
