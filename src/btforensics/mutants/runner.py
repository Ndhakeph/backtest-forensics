"""Run the catalogue through the certifier, score it, and render the detection matrix.

The score is a waterfall over the planted defects that were caught, so the three tiers
add up to the total:

1. future-only: the failing set meets {F-future, F-truncate}, the conventional suffix
   check that existing tools ship;
2. added by the fill-time rule: not in tier 1, and the failing set meets {F-samebar,
   F-aux, F-actions};
3. added by ledger and metric invariants: every other caught row (only L and M fail).

A row such as X2 (F-samebar and L6-adverse) or T6 (F-aux and M-recompute) is counted in
tier 2, the first tier that catches it.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Literal

from btforensics.integrity import Certificate, certify, clopper_pearson
from btforensics.mutants import catalogue
from btforensics.mutants.catalogue import Mutant

Actual = Literal["PASS", "FAIL", "NO-EVIDENCE"]
FUTURE_ONLY = frozenset({"F-future", "F-truncate"})
FILL_TIME = frozenset({"F-samebar", "F-aux", "F-actions"})
CONTROL_CLASSES = ("equivalent", "boundary", "control")


@dataclass(frozen=True, slots=True)
class Row:
    """One catalogue row after certification."""

    mutant: Mutant
    certificate: Certificate
    actual: Actual
    failing: frozenset[str]
    matches: bool


@dataclass(frozen=True, slots=True)
class Summary:
    """Counts behind the headline. Tiers hold ids of caught planted rows, in catalogue order."""

    planted: int
    caught: int
    ci: tuple[float, float] | None  # Clopper-Pearson 95% on caught / planted
    survivors_by_design: tuple[tuple[str, str], ...]  # (id, why) of blind spots that passed
    controls_false_positive: tuple[int, int]  # (FAIL count, controls run)
    future_only_caught: tuple[str, ...]
    samebar_only_caught: tuple[str, ...]
    ledger_metric_caught: tuple[str, ...]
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


def run_catalogue(
    r: int = 32, seed: int = 0, only: Collection[str] | None = None
) -> tuple[Row, ...]:
    """Certify every row (or the ids in ``only``, in catalogue order) with r samples a probe."""
    rows_in = catalogue.CATALOGUE  # read at call time, so tests can patch the catalogue
    if only is not None:
        unknown = sorted(set(only) - {m.id for m in rows_in})
        if unknown:
            raise ValueError(f"unknown mutant ids: {', '.join(unknown)}")
        rows_in = tuple(m for m in rows_in if m.id in set(only))
    rows: list[Row] = []
    for m in rows_in:
        cert = certify(m.backtest(), m.market(), r=r, seed=seed)
        actual = _actual(cert)
        failing = cert.failing()
        rows.append(Row(m, cert, actual, failing, _matches(m, actual, failing)))
    return tuple(rows)


def summary(rows: Sequence[Row]) -> Summary:
    planted = [x for x in rows if x.mutant.expected == "FAIL"]
    caught = [x for x in planted if x.actual == "FAIL"]
    future = tuple(x.mutant.id for x in caught if x.failing & FUTURE_ONLY)
    fill = tuple(x.mutant.id for x in caught if x.mutant.id not in future and x.failing & FILL_TIME)
    rest = tuple(x.mutant.id for x in caught if x.mutant.id not in future + fill)
    controls = [x for x in rows if x.mutant.cls in CONTROL_CLASSES]
    return Summary(
        planted=len(planted),
        caught=len(caught),
        ci=clopper_pearson(len(caught), len(planted)) if planted else None,
        survivors_by_design=tuple(
            (x.mutant.id, x.mutant.why)
            for x in rows
            if x.mutant.cls == "blind-spot" and x.actual == "PASS"
        ),
        controls_false_positive=(sum(x.actual == "FAIL" for x in controls), len(controls)),
        future_only_caught=future,
        samebar_only_caught=fill,
        ledger_metric_caught=rest,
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


def render(rows: Sequence[Row], s: Summary) -> str:
    """Markdown: the headline block, the detection matrix, and the survivors explained."""
    ci = f"{s.ci[0]:.2f} to {s.ci[1]:.2f}" if s.ci is not None else "n/a"
    survivors = ", ".join(i for i, _ in s.survivors_by_design) or "none"
    flagged, n_controls = s.controls_false_positive
    lines = [
        f"Planted defects caught: {s.caught}/{s.planted} (95% CI {ci})",
        "Future-only probes (truncation and future corruption, the common open-source check)"
        f" catch: {len(s.future_only_caught)}/{s.planted}",
        "Added by the fill-time rule (same-bar, auxiliary, corporate actions): "
        f"{len(s.samebar_only_caught)}",
        f"Added by ledger and metric invariants: {len(s.ledger_metric_caught)}",
        f"Survivors by design: {survivors}",
        f"Controls flagged: {flagged}/{n_controls}",
        "",
        "| id | class | expected | actual | failing probes | detection | match |",
        "|---|---|---|---|---|---|---|",
    ]
    for x in rows:
        failing = ", ".join(sorted(x.failing)) or "-"
        lines.append(
            f"| {x.mutant.id} | {x.mutant.cls} | {x.mutant.expected} | {x.actual} | {failing} "
            f"| {_detection(x)} | {'yes' if x.matches else 'NO'} |"
        )
    if s.mismatches:
        lines += ["", f"Mismatches: {', '.join(s.mismatches)}"]
    lines += ["", "## Survivors, explained", ""]
    survived = {i for i, _ in s.survivors_by_design}
    blind = [x.mutant for x in rows if x.mutant.id in survived]
    lines += [f"- {m.id} ({m.title}): {m.why}." for m in blind] or ["- none in this run"]
    return "\n".join(lines) + "\n"
