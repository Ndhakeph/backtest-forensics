"""The runner: matching rules, the ablation summary, and the rendered report."""

from __future__ import annotations

import dataclasses

import pytest

from btforensics.integrity import INVARIANTS, PROBES, Certificate, ProbeResult
from btforensics.mutants import catalogue
from btforensics.mutants.catalogue import CATALOGUE, Mutant
from btforensics.mutants.runner import FAMILIES, Row, render, run_catalogue, summary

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


def test_families_partition_every_probe_and_invariant() -> None:
    names = [n for _, family in FAMILIES for n in family]
    assert sorted(names) == sorted((*PROBES, *INVARIANTS))
    assert [f for f, _ in FAMILIES] == ["future-only", "fill-time", "invariants"]


def test_ablation_counts_catches_unique_catches_and_survival_without_each_family() -> None:
    s = summary(_expected_rows())
    assert s.planted == 36 and s.caught == 36
    assert s.reviewer_found == (18, 18)
    by = {a.family: a for a in s.ablation}
    assert by["future-only"].catches == ("T1", "T2", "T3", "T5")
    assert by["future-only"].unique == ()
    assert len(by["future-only"].without) == 36
    assert set(by["fill-time"].catches) == {
        "T1",
        "T2",
        "T3",
        "T4",
        "X4",
        "T5",
        "T6",
        "X2",
        "X5",
        "R1",
        "R2",
        "R5",
        "R10",
        "R11",
        "R16",
        "R17",
    }
    assert by["fill-time"].unique == ("T4", "X4", "X5", "R1", "R2", "R5", "R10", "R16", "R17")
    assert len(by["fill-time"].without) == 27
    assert by["invariants"].unique == (
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
        "X1",
        "X3",
        "M1",
        "M2",
        "R3",
        "R4",
        "R6",
        "R7",
        "R8",
        "R9",
        "R12",
        "R13",
        "R14",
        "R15",
        "R18",
    )
    assert set(by["invariants"].catches) == {*by["invariants"].unique, "T6", "X2", "R11"}
    assert len(by["invariants"].without) == 16
    assert [i for i, _ in s.survivors_by_design] == ["T7", "K1", "T9", "T8"]
    assert s.controls_flagged == (0, 14)
    assert s.false_alarms == (0, 15)
    assert s.mismatches == ()


def test_ablation_does_not_depend_on_family_order() -> None:
    """A row caught by two families counts for both; nothing is credited to the first."""
    rows = [_row("X2", "FAIL", {"F-samebar": (3, 8), "L6-adverse": (3, 8)})]
    by = {a.family: a for a in summary(rows).ablation}
    assert by["fill-time"].catches == by["invariants"].catches == ("X2",)
    assert by["fill-time"].unique == by["invariants"].unique == ()
    assert by["fill-time"].without == by["invariants"].without == ("X2",)


def test_render_headline_lines_present() -> None:
    rows = _expected_rows()
    text = render(rows, summary(rows))
    lines = text.splitlines()
    for line in (
        "Planted defects caught: 36/36 (census of hand-built catalogue)",
        "Reviewer-found defects caught: 18/18",
        "Future-only probes (the common open-source check) catch: 4/36",
        "Caught only by the fill-time rule: T4, X4, X5, R1, R2, R5, R10, R16, R17",
        "Caught only by ledger and metric invariants: L1, L2, L3, L4, L5, X1, X3, M1, M2, R3, R4, "
        "R6, R7, R8, R9, R12, R13, R14, R15, R18",
        "Survivors by design: T7, K1, T9, T8",
        "Controls flagged: 0/14",
        "Two-way score: 36/36 planted defects detected; 0/15 false alarms among controls and"
        " equivalents",
        "| family | probes | catches | only it catches | still caught without it |",
        "| future-only | F-future, F-truncate | 4/36 | 0 | 36/36 |",
        "| fill-time | F-actions, F-aux, F-samebar, F-sweep | 16/36 | 9 | 27/36 |",
        "| invariants | D-declared, L-equity, L1-cash, L2-fees, L3-solvency, L4-range, "
        "L5-position, L6-adverse, L7-income, M-recompute | 23/36 | 20 | 16/36 |",
    ):
        assert line in lines, line
    assert "95% CI" not in text
    assert (
        "| id | class | expected | actual | failing probes | detection | errors | match |" in lines
    )
    assert "## Survivors, explained" in lines
    assert "F-samebar 3/8" in text
    assert "Mismatches" not in text
    assert chr(0x2014) not in text  # no em dash placeholder


def test_a_caught_blind_spot_is_a_mismatch_not_a_survivor() -> None:
    rows = [_row("T7", "FAIL", {"F-future": (1, 8)}), _row("K1", "PASS"), _row("C0a", "FAIL")]
    s = summary(rows)
    assert [i for i, _ in s.survivors_by_design] == ["K1"]
    assert s.controls_flagged == (1, 1)
    assert set(s.mismatches) == {"T7", "C0a"}
    text = render(rows, s)
    assert "Survivors by design: K1" in text.splitlines()
    assert s.false_alarms == (1, 1)
    assert "Mismatches: T7, C0a" in text.splitlines()
    explained = text.split("## Survivors, explained")[1]
    assert "- K1 " in explained and "T7" not in explained


def test_no_planted_rows_renders_without_an_interval() -> None:
    rows = [_row("C0a", "PASS")]
    s = summary(rows)
    assert s.planted == 0 and s.reviewer_found == (0, 0)
    text = render(rows, s)
    assert "Planted defects caught: 0/0 (census of hand-built catalogue)" in text.splitlines()
    assert "Reviewer-found defects caught: 0/0" in text.splitlines()
    assert "95% CI" not in text
    assert "Caught only by the fill-time rule: none" in text.splitlines()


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


def test_rows_do_not_depend_on_the_number_of_processes() -> None:
    """The full catalogue runs in CI through ``btf mutants``, which exits 1 on a mismatch."""
    ids = ["L1", "R4"]
    one, two = (run_catalogue(r=2, seed=0, only=ids, jobs=n) for n in (1, 2))
    assert [x.certificate for x in one] == [x.certificate for x in two]
    assert all(x.matches for x in one)
    with pytest.raises(ValueError, match="jobs"):
        run_catalogue(r=2, only=ids, jobs=0)


def test_render_shows_errors_per_probe_when_any_sample_raised() -> None:
    """A probe can PASS while some samples raised; the table must not hide that."""
    results = (
        ProbeResult("F-future", 32, 29, 0, 3, "PASS", None, "", None),
        ProbeResult("F-truncate", 32, 32, 0, 0, "PASS", None, "", None),
        ProbeResult("F-samebar", 32, 30, 0, 2, "PASS", None, "", None),
    )
    row = Row(BY_ID["C0a"], Certificate(results, "PASS", 0, 32), "PASS", frozenset(), True)
    clean = _row("C0b", "PASS")
    lines = render([row, clean], summary([row, clean])).splitlines()
    assert (
        "| id | class | expected | actual | failing probes | detection | errors | match |" in lines
    )
    assert "| C0a | control | PASS | PASS | - | - | F-future 3, F-samebar 2 | yes |" in lines
    assert "| C0b | control | PASS | PASS | - | - | - | yes |" in lines
