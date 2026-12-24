"""``btf``: the mutants subcommand prints the report, writes JSON, and exits on mismatch."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from btforensics.cli import main
from btforensics.mutants import catalogue


def test_cli_mutants_only_flag(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    out = tmp_path / "rows.json"
    code = main(["mutants", "--r", "16", "--seed", "0", "--only", "C0a,T4", "--json", str(out)])
    text = capsys.readouterr().out
    assert code == 0, text
    assert "Planted defects caught: 1/1" in text
    assert "Reviewer-found defects caught: 0/0" in text
    assert "95% CI" not in text
    assert "Controls flagged: 0/1" in text
    assert "| T4 | temporal | FAIL | FAIL | F-samebar, F-sweep |" in text
    data = json.loads(out.read_text())
    assert [r["id"] for r in data["rows"]] == ["T4", "C0a"]  # catalogue order
    assert data["rows"][0]["failing"] == ["F-samebar", "F-sweep"]
    assert any(p["ci"] is not None for p in data["rows"][0]["probes"])
    assert "ci" not in data["summary"]
    assert data["summary"]["reviewer_found"] == [0, 0]
    assert data["summary"]["planted"] == 1 and data["summary"]["mismatches"] == []
    assert data["r"] == 16 and data["seed"] == 0
    fill_time = data["summary"]["ablation"][1]
    assert fill_time["family"] == "fill-time" and fill_time["unique"] == ["T4"]
    assert data["summary"]["false_alarms"] == [0, 1]


def test_cli_reviewer_found_rows(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    out = tmp_path / "reviewer.json"
    code = main(["mutants", "--r", "16", "--seed", "0", "--only", "R4,C4", "--json", str(out)])
    text = capsys.readouterr().out
    assert code == 0, text
    assert "Reviewer-found defects caught: 1/1" in text
    assert "95% CI" not in text
    data = json.loads(out.read_text())
    assert "ci" not in data["summary"]
    assert data["summary"]["reviewer_found"] == [1, 1]
    assert data["rows"][0]["failing"] == ["L-equity"]
    assert data["rows"][1]["actual"] == "PASS"


def test_runner_mismatch_exits_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = tuple(
        dataclasses.replace(m, expected="FAIL", expected_probes=frozenset({"F-future"}))
        if m.id == "C0a"
        else m
        for m in catalogue.CATALOGUE
    )
    monkeypatch.setattr(catalogue, "CATALOGUE", rows)
    assert main(["mutants", "--r", "16", "--only", "C0a", "--jobs", "1"]) == 1
    assert "Mismatches: C0a" in capsys.readouterr().out


def test_unknown_id_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["mutants", "--only", "C0a,NOPE"])
    assert exc.value.code == 2
    assert "NOPE" in capsys.readouterr().err


def test_a_subcommand_is_required() -> None:
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


@pytest.mark.parametrize("r", ["0", "8", "15"])
def test_r_below_sixteen_is_a_usage_error(r: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["mutants", "--r", r])
    assert exc.value.code == 2
    assert "exact-set matching needs at least 16 samples" in capsys.readouterr().err


def test_help_documents_the_floor_and_the_measured_stability(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        main(["mutants", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "at least 16" in text and "seeds 0 to 14" in text
