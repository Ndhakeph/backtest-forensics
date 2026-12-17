"""The runner: matching rules, the waterfall summary, and the rendered report."""

from __future__ import annotations

import dataclasses

import pytest

from btforensics.integrity import Certificate, ProbeResult
from btforensics.mutants import catalogue
from btforensics.mutants.catalogue import CATALOGUE, Mutant
from btforensics.mutants.runner import Row, render, run_catalogue, summary

BY_ID = {m.id: m for m in CATALOGUE}


def _cert(verdict: str, failing: dict[str, tuple[int, int]]) -> Certificate:
    results = tuple(
        ProbeResult(name, live, live, det, 0, "FAIL", None, "", None)
        for name, (det, live) in failing.items()
    )
    return Certificate(results, verdict, 0, 1)  # type: ignore[arg-type]


def _row(mid: str, actual: str, failing: dict[str, tuple[int, int]] | None = None) -> Row:
    m = BY_ID[mid]
    cert = _cert(actual, failing or {})
    names = cert.failing()
    if m.expected == "FAIL":
        ok = actual == "FAIL" and names == m.expected_probes
    else:
        ok = actual == "PASS"
    return Row(m, cert, actual, names, ok)  # type: ignore[arg-type]


def _expected_rows() -> list[Row]:
    rows = []
    for m in CATALOGUE:
        if m.expected == "FAIL":
            rows.append(_row(m.id, "FAIL", {p: (3, 8) for p in m.expected_probes}))
        else:
            rows.append(_row(m.id, "PASS"))
    return rows


def test_waterfall_partitions_the_caught_rows() -> None:
    s = summary(_expected_rows())
    assert s.planted == 18 and s.caught == 18
    assert set(s.future_only_caught) == {"T1", "T2", "T3", "T5"}
    assert set(s.samebar_only_caught) == {"T4", "X4", "X5", "X2", "T6"}
    assert set(s.ledger_metric_caught) == {
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
        "X1",
        "X3",
        "M1",
        "M2",
    }
    tiers = len(s.future_only_caught) + len(s.samebar_only_caught) + len(s.ledger_metric_caught)
    assert tiers == s.caught
    assert s.ci is not None and s.ci[1] == 1.0
    assert [i for i, _ in s.survivors_by_design] == ["T7", "K1"]
    assert s.controls_false_positive == (0, 5)
    assert s.mismatches == ()


def test_render_headline_lines_present() -> None:
    rows = _expected_rows()
    text = render(rows, summary(rows))
    lines = text.splitlines()
    for line in (
        "Planted defects caught: 18/18 (95% CI 0.81 to 1.00)",
        "Future-only probes (truncation and future corruption, the common open-source check)"
        " catch: 4/18",
        "Added by the fill-time rule (same-bar, auxiliary, corporate actions): 5",
        "Added by ledger and metric invariants: 9",
        "Survivors by design: T7, K1",
        "Controls flagged: 0/5",
    ):
        assert line in lines, line
    assert "| id | class | expected | actual | failing probes | detection | match |" in lines
    assert "## Survivors, explained" in lines
    assert "F-samebar 3/8" in text
    assert "Mismatches" not in text
    assert chr(0x2014) not in text  # no em dash placeholder


def test_a_caught_blind_spot_is_a_mismatch_not_a_survivor() -> None:
    rows = [_row("T7", "FAIL", {"F-future": (1, 8)}), _row("K1", "PASS"), _row("C0a", "FAIL")]
    s = summary(rows)
    assert [i for i, _ in s.survivors_by_design] == ["K1"]
    assert s.controls_false_positive == (1, 1)
    assert set(s.mismatches) == {"T7", "C0a"}
    text = render(rows, s)
    assert "Survivors by design: K1" in text.splitlines()
    assert "Mismatches: T7, C0a" in text.splitlines()
    explained = text.split("## Survivors, explained")[1]
    assert "- K1 " in explained and "T7" not in explained


def test_no_planted_rows_renders_without_an_interval() -> None:
    rows = [_row("C0a", "PASS")]
    s = summary(rows)
    assert s.planted == 0 and s.ci is None
    assert "Planted defects caught: 0/0 (95% CI n/a)" in render(rows, s).splitlines()


def test_wrong_probe_set_is_a_mismatch() -> None:
    row = _row("T4", "FAIL", {"F-samebar": (1, 8), "L6-adverse": (1, 8)})
    assert not row.matches
    assert summary([row]).mismatches == ("T4",)


def test_run_catalogue_only_and_unknown_ids() -> None:
    rows = run_catalogue(r=4, seed=0, only=["C0a"])
    assert [r.mutant.id for r in rows] == ["C0a"]
    assert rows[0].actual == "PASS" and rows[0].matches
    with pytest.raises(ValueError, match="ZZ"):
        run_catalogue(r=4, only=["ZZ"])


def test_runner_reads_the_catalogue_at_call_time(monkeypatch: pytest.MonkeyPatch) -> None:
    wrong: Mutant = dataclasses.replace(
        BY_ID["C0a"], expected="FAIL", expected_probes=frozenset({"F-future"})
    )
    monkeypatch.setattr(
        catalogue, "CATALOGUE", tuple(wrong if m.id == "C0a" else m for m in CATALOGUE)
    )
    (row,) = run_catalogue(r=4, only=["C0a"])
    assert row.actual == "PASS" and not row.matches


@pytest.mark.slow
@pytest.mark.parametrize("mid", [m.id for m in CATALOGUE])
def test_each_catalogue_row_matches(mid: str) -> None:
    (row,) = run_catalogue(r=16, seed=0, only=[mid])
    shown = "; ".join(
        f"{p.probe}={p.verdict} {p.detected}/{p.live}" for p in row.certificate.results
    )
    assert row.matches, f"{mid}: actual {row.actual}, failing {sorted(row.failing)}; {shown}"
