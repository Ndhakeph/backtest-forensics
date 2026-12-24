"""Run the catalogue through the certifier, score it, and render the detection matrix.

The score is an ablation over three probe families, so no family is credited with a row
just because it was counted first:

- future-only: F-future and F-truncate, the conventional suffix check existing tools ship;
- fill-time: F-samebar, F-aux, F-actions and F-sweep, the rule that nothing printing at or
  after an execution instant may move what executes there (F-sweep applies it at every bar);
- invariants: the ledger, metric and declaration checks.

For each family: the planted defects it catches at all, those only it catches, and those
still caught by the other two when it is removed. A row such as X2 (F-samebar and
L6-adverse) counts as caught for both of its families and unique to neither.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Collection, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Literal

from btforensics.integrity import INVARIANTS, Certificate, certify
from btforensics.mutants import catalogue
from btforensics.mutants.catalogue import Mutant

Actual = Literal["PASS", "FAIL", "NO-EVIDENCE"]
FAMILIES: tuple[tuple[str, frozenset[str]], ...] = (
    ("future-only", frozenset({"F-future", "F-truncate"})),
    ("fill-time", frozenset({"F-samebar", "F-aux", "F-actions", "F-sweep"})),
    ("invariants", frozenset(INVARIANTS)),
)
CONTROL_CLASSES = ("boundary", "control")  # must pass; with "equivalent", the false alarms


@dataclass(frozen=True, slots=True)
class Row:
    """One catalogue row after certification."""

    mutant: Mutant
    certificate: Certificate
    actual: Actual
    failing: frozenset[str]
    matches: bool


@dataclass(frozen=True, slots=True)
class Ablation:
    """One family's share of the caught planted rows; ids in catalogue order."""

    family: str
    probes: tuple[str, ...]
    catches: tuple[str, ...]  # its failing probes include one of the family's
    unique: tuple[str, ...]  # caught by this family and by no other
    without: tuple[str, ...]  # still caught when this family's verdicts are ignored


@dataclass(frozen=True, slots=True)
class Summary:
    """Counts behind the headline."""

    planted: int
    caught: int
    reviewer_found: tuple[int, int]  # (caught, planted) among reviewer-found rows
    ablation: tuple[Ablation, ...]
    survivors_by_design: tuple[tuple[str, str], ...]  # (id, why) of blind spots that passed
    controls_flagged: tuple[int, int]  # (FAIL count, controls and boundary rows run)
    false_alarms: tuple[int, int]  # (FAIL count, controls plus equivalent rows run)
    mismatches: tuple[str, ...]


def _actual(cert: Certificate) -> Actual:
    v = cert.verdict
    if v == "N/A":  # ``overall`` never returns N/A; guard the narrowing anyway
        raise ValueError("a certificate's overall verdict cannot be N/A")
    return v


def _matches(m: Mutant, actual: Actual, failing: frozenset[str]) -> bool:
    if m.expected == "FAIL":
        return actual == "FAIL" and failing == m.expected_probes
    return actual == "PASS"


def _certify_row(mid: str, r: int, seed: int) -> Certificate:
    """One row's certificate, looked up by id: a row's market and backtest cannot be pickled."""
    m = next(m for m in catalogue.CATALOGUE if m.id == mid)
    return certify(m.backtest(), m.market(), r=r, seed=seed, costs=m.costs)


def run_catalogue(
    r: int = 32, seed: int = 0, only: Collection[str] | None = None, jobs: int = 1
) -> tuple[Row, ...]:
    """Certify every row (or the ids in ``only``, in catalogue order) with r samples a probe.

    ``jobs`` is the number of processes; it changes the running time and nothing else.
    """
    if jobs < 1:
        raise ValueError(f"jobs must be at least 1, got {jobs}")
    rows_in = catalogue.CATALOGUE  # read at call time, so tests can patch the catalogue
    if only is not None:
        unknown = sorted(set(only) - {m.id for m in rows_in})
        if unknown:
            raise ValueError(f"unknown mutant ids: {', '.join(unknown)}")
        rows_in = tuple(m for m in rows_in if m.id in set(only))
    ids = [m.id for m in rows_in]
    n = len(ids)
    certs: Iterable[Certificate]
    if jobs == 1:
        certs = map(_certify_row, ids, [r] * n, [seed] * n)
    else:
        # A fresh interpreter each: forking a process that already has threads can deadlock.
        spawn = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(min(jobs, max(n, 1)), mp_context=spawn) as pool:
            certs = list(pool.map(_certify_row, ids, [r] * n, [seed] * n))
    rows: list[Row] = []
    for m, cert in zip(rows_in, certs, strict=True):
        actual = _actual(cert)
        failing = cert.failing()
        rows.append(Row(m, cert, actual, failing, _matches(m, actual, failing)))
    return tuple(rows)


def _ablation(caught: Sequence[Row]) -> tuple[Ablation, ...]:
    out = []
    for name, family in FAMILIES:
        others = frozenset().union(*(f for n, f in FAMILIES if n != name))
        out.append(
            Ablation(
                family=name,
                probes=tuple(sorted(family)),
                catches=tuple(x.mutant.id for x in caught if x.failing & family),
                unique=tuple(
                    x.mutant.id for x in caught if x.failing & family and not x.failing & others
                ),
                without=tuple(x.mutant.id for x in caught if x.failing - family),
            )
        )
    return tuple(out)


def _flagged(rows: Sequence[Row], classes: Collection[str]) -> tuple[int, int]:
    picked = [x for x in rows if x.mutant.cls in classes]
    return (sum(x.actual == "FAIL" for x in picked), len(picked))


def summary(rows: Sequence[Row]) -> Summary:
    planted = [x for x in rows if x.mutant.expected == "FAIL"]
    caught = [x for x in planted if x.actual == "FAIL"]
    reviewer = [x for x in planted if x.mutant.reviewer_found]
    reviewer_caught = [x for x in reviewer if x.actual == "FAIL"]
    return Summary(
        planted=len(planted),
        caught=len(caught),
        reviewer_found=(len(reviewer_caught), len(reviewer)),
        ablation=_ablation(caught),
        survivors_by_design=tuple(
            (x.mutant.id, x.mutant.why)
            for x in rows
            if x.mutant.cls == "blind-spot" and x.actual == "PASS"
        ),
        controls_flagged=_flagged(rows, CONTROL_CLASSES),
        false_alarms=_flagged(rows, (*CONTROL_CLASSES, "equivalent")),
        mismatches=tuple(x.mutant.id for x in rows if not x.matches),
    )


def _detection(row: Row) -> str:
    probes = {p.probe: p for p in row.certificate.results}
    parts = [
        f"{name} {probes[name].detected}/{probes[name].live}"
        for name in sorted(row.failing)
        if name in probes
    ]
    return ", ".join(parts) if parts else "-"


def _errors(row: Row) -> str:
    """Probes with samples that raised (no evidence either way), so a PASS cannot hide them."""
    parts = [f"{p.probe} {p.errors}" for p in row.certificate.results if p.errors]
    return ", ".join(parts) if parts else "-"


def render(rows: Sequence[Row], s: Summary) -> str:
    """Markdown: the headline block, the detection matrix, and the survivors explained."""
    survivors = ", ".join(i for i, _ in s.survivors_by_design) or "none"
    by = {a.family: a for a in s.ablation}
    rev_caught, rev_total = s.reviewer_found
    flagged, n_controls = s.controls_flagged
    alarms, n_alarm = s.false_alarms
    lines = [
        f"Planted defects caught: {s.caught}/{s.planted} (census of hand-built catalogue)",
        f"Reviewer-found defects caught: {rev_caught}/{rev_total}",
        "Future-only probes (the common open-source check) catch: "
        f"{len(by['future-only'].catches)}/{s.planted}",
        f"Caught only by the fill-time rule: {', '.join(by['fill-time'].unique) or 'none'}",
        "Caught only by ledger and metric invariants: "
        f"{', '.join(by['invariants'].unique) or 'none'}",
        f"Survivors by design: {survivors}",
        f"Controls flagged: {flagged}/{n_controls}",
        f"Two-way score: {s.caught}/{s.planted} planted defects detected; {alarms}/{n_alarm} "
        "false alarms among controls and equivalents",
        "",
        "| family | probes | catches | only it catches | still caught without it |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {a.family} | {', '.join(a.probes)} | {len(a.catches)}/{s.planted} | {len(a.unique)} "
        f"| {len(a.without)}/{s.planted} |"
        for a in s.ablation
    ]
    lines += [
        "",
        "| id | class | expected | actual | failing probes | detection | errors | match |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for x in rows:
        failing = ", ".join(sorted(x.failing)) or "-"
        lines.append(
            f"| {x.mutant.id} | {x.mutant.cls} | {x.mutant.expected} | {x.actual} | {failing} "
            f"| {_detection(x)} | {_errors(x)} | {'yes' if x.matches else 'NO'} |"
        )
    if s.mismatches:
        lines += ["", f"Mismatches: {', '.join(s.mismatches)}"]
    lines += ["", "## Survivors, explained", ""]
    survived = {i for i, _ in s.survivors_by_design}
    blind = [x.mutant for x in rows if x.mutant.id in survived]
    lines += [f"- {m.id} ({m.title}): {m.why}." for m in blind] or ["- none in this run"]
    return "\n".join(lines) + "\n"
