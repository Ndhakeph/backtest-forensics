"""Model-validation report generator for ``btf certify``.

Stdlib only (part of the certified core). Resolves a backtest target and market, runs the
certifier once to capture both the baseline ``RunRecord`` and the ``Certificate``, maps
results to severities, and writes ``findings.json``, ``evidence.json``, and ``report.md``.
"""

from __future__ import annotations

import importlib
import json
import math
import platform
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import btforensics
from btforensics.costs import CostModel, IndiaDelivery
from btforensics.data import Market, loader
from btforensics.data.loader import DataError
from btforensics.engine import fixtures
from btforensics.engine.record import METRIC_KEYS, Backtest, RunRecord
from btforensics.integrity import (
    Certificate,
    NotRepeatable,
    ProbeResult,
    certify_run,
    miss_probability,
)
from btforensics.integrity.invariants import accepted_metrics, metric_matches

__all__ = [
    "COST_SCHEDULES",
    "CRITICAL_RESULTS",
    "FAIL_ON_RANK",
    "MAJOR_RESULTS",
    "SEVERITY_RANK",
    "CertifyInputError",
    "FailOn",
    "Finding",
    "MarketSpec",
    "ReportBundle",
    "Severity",
    "build_evidence",
    "certify_target",
    "extract_findings",
    "finding_severity",
    "load_market",
    "load_target",
    "render_markdown",
    "severity_for_name",
    "should_fail",
    "write_report",
]

Severity = Literal["Critical", "Major", "Minor"]
FailOn = Literal["critical", "major", "minor"]

CRITICAL_RESULTS: frozenset[str] = frozenset(
    {"L1-cash", "L3-solvency", "L5-position", "D-declared"}
)
MAJOR_RESULTS: frozenset[str] = frozenset(
    {"L2-fees", "L4-range", "L6-adverse", "L7-income", "M-recompute"}
)
COST_SCHEDULES: dict[str, CostModel] = {"nse-delivery": IndiaDelivery()}
"""Fee schedules ``--costs`` can hold a backtest to. Zero brokerage, so only statutory and
exchange charges are demanded: a broker may charge more, never less."""
LEAK_SHARES = (0.01, 0.05, 0.10)  # shares of bars for the "what a PASS can miss" table

SEVERITY_RANK: dict[Severity, int] = {"Minor": 1, "Major": 2, "Critical": 3}
FAIL_ON_RANK: dict[FailOn, int] = {"minor": 1, "major": 2, "critical": 3}

DAILY_DATA_LIMITATIONS: tuple[str, ...] = (
    "- Intrabar order of stop and target: daily OHLC bars do not record whether the high or "
    "the low printed first, so when both a stop and a target lie inside a bar the fill order "
    "cannot be determined from daily data.",
    "- Auction and circuit mechanics: opening and closing auctions, upper and lower circuit "
    "limits, and trading halts are invisible in daily OHLCV prints; a bar touching a limit "
    "may have offered no executable liquidity.",
    "- Partial fills and queue position: resting limit orders depend on order-book depth and "
    "queue priority, and large orders may fill only partially or move the price beyond a "
    "fixed slippage assumption.",
    "- Latency: signal computation time, order routing, and exchange acknowledgement delays "
    "are not observable at daily bar resolution.",
    "- Settlement: clearing cycles (such as T+1), margin calls, short-sell borrow "
    "availability, and cash settlement timing are not captured by daily bar data.",
)


class CertifyInputError(ValueError):
    """Invalid target specifier, market name, manifest file, or CLI parameter."""


@dataclass(frozen=True, slots=True)
class Finding:
    """One finding extracted from a ``ProbeResult``."""

    id: str
    result: str
    severity: Severity
    verdict: Literal["FAIL", "NO-EVIDENCE"]
    first_bar: int | None
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "result": self.result,
            "severity": self.severity,
            "verdict": self.verdict,
            "first_bar": self.first_bar,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class MarketSpec:
    """Resolved market and its provenance for ``evidence.json`` and ``report.md``."""

    market: Market
    label: str
    manifest_path: str | None = None
    file_hashes: tuple[tuple[str, str], ...] = ()

    def evidence_value(self) -> str | dict[str, object]:
        if self.manifest_path is None:
            return self.label
        return {
            "manifest": self.manifest_path,
            "files": dict(self.file_hashes),
        }


@dataclass(frozen=True, slots=True)
class ReportBundle:
    """Complete outputs of a certification run."""

    target: str
    market_spec: MarketSpec
    certificate: Certificate
    baseline: RunRecord
    findings: tuple[Finding, ...]
    evidence: dict[str, object]
    markdown: str


def _one_line(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    return text or type(exc).__name__


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _fmt_rupees(value: float) -> str:
    if not math.isfinite(value):
        return str(value)
    if value < 0:
        return f"-Rs {abs(value):,.2f}"
    return f"Rs {value:,.2f}"


def _fmt_num(value: float) -> str:
    if not math.isfinite(value):
        return str(value)
    return f"{value:.6f}"


def _fmt_ci(ci: tuple[float, float] | None) -> str:
    if ci is None:
        return "-"
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


# ------------------------------------------------------------ severity and findings


def severity_for_name(name: str) -> Literal["Critical", "Major"]:
    """Fixed severity table for FAIL results; unknown names are Critical."""
    if name.startswith(("F-", "L-")) or name in CRITICAL_RESULTS:
        return "Critical"
    if name in MAJOR_RESULTS:
        return "Major"
    return "Critical"


def finding_severity(result: ProbeResult) -> Severity | None:
    """Severity of a single result, or None when PASS or N/A."""
    if result.verdict == "FAIL":
        return severity_for_name(result.probe)
    if result.verdict == "NO-EVIDENCE":
        return "Minor"
    return None


def extract_findings(results: Sequence[ProbeResult]) -> tuple[Finding, ...]:
    """Extract findings ordered by severity (Critical, Major, Minor) then result order."""
    ranked: list[tuple[int, int, ProbeResult, Severity]] = []
    for idx, item in enumerate(results):
        sev = finding_severity(item)
        if sev is not None:
            ranked.append((-SEVERITY_RANK[sev], idx, item, sev))
    ranked.sort(key=lambda entry: (entry[0], entry[1]))
    out: list[Finding] = []
    for num, (_, _, item, sev) in enumerate(ranked, start=1):
        verdict: Literal["FAIL", "NO-EVIDENCE"] = (
            "FAIL" if item.verdict == "FAIL" else "NO-EVIDENCE"
        )
        out.append(
            Finding(
                id=f"F{num:03d}",
                result=item.probe,
                severity=sev,
                verdict=verdict,
                first_bar=item.first_bar,
                detail=item.detail,
            )
        )
    return tuple(out)


def should_fail(findings: Sequence[Finding], fail_on: FailOn = "major") -> bool:
    """True when at least one finding is at or above ``fail_on``."""
    threshold = FAIL_ON_RANK[fail_on]
    return any(SEVERITY_RANK[f.severity] >= threshold for f in findings)


# ------------------------------------------------------------ target and market loading


def load_target(target: str) -> Backtest:
    """Import ``package.module:function`` and wrap it as a ``Backtest``."""
    module_name, sep, attr_path = target.partition(":")
    if not sep or not module_name or not attr_path or ":" in attr_path:
        raise CertifyInputError(f"invalid target {target!r}: expected 'package.module:function'")
    # An installed command does not look in the folder it is run from, as ``python -m`` does.
    here = str(Path.cwd())
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        obj: object = importlib.import_module(module_name)
    except Exception as exc:
        raise CertifyInputError(
            f"cannot import target module {module_name!r}: {_one_line(exc)}"
        ) from exc
    parts = attr_path.split(".")
    if any(not part for part in parts):
        raise CertifyInputError(f"invalid target attribute {attr_path!r} in {target!r}")
    for part in parts:
        if not hasattr(obj, part):
            raise CertifyInputError(
                f"target {target!r}: attribute {part!r} not found in {module_name!r}"
            )
        obj = getattr(obj, part)
    if not callable(obj):
        raise CertifyInputError(f"target {target!r} is not callable")
    fn = obj

    def backtest(market: Market) -> RunRecord:
        rec = fn(market)
        if not isinstance(rec, RunRecord):
            raise TypeError(f"target {target!r} returned {type(rec).__name__}, expected RunRecord")
        return rec

    return backtest


def _manifest_hashes(manifest_path: Path, raw_manifest: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw_manifest, dict):
        raise CertifyInputError(f"manifest {manifest_path} must be a JSON object")
    files = raw_manifest.get("files")
    if not isinstance(files, dict):
        raise CertifyInputError(f"manifest {manifest_path} is missing a 'files' object")
    keys: list[str] = []
    for key in files:
        if not isinstance(key, str):
            raise CertifyInputError(f"manifest {manifest_path} has a non-string file key")
        keys.append(key)
    root = manifest_path.parent
    return tuple((name, loader.sha256(root / name)) for name in sorted(keys))


def load_market(market_spec: str) -> MarketSpec:
    """Resolve a fixture name in ``btforensics.engine.fixtures`` or a manifest JSON path."""
    fn = getattr(fixtures, market_spec, None) if market_spec.startswith("fixture_") else None
    if callable(fn):
        built = fn()
        if isinstance(built, Market):
            return MarketSpec(market=built, label=market_spec)
    path = Path(market_spec)
    if not path.is_file():
        raise CertifyInputError(
            f"market {market_spec!r} is neither a known fixture nor an existing manifest file"
        )
    try:
        market = loader.load(path)
        raw_manifest: object = json.loads(path.read_text(encoding="utf-8"))
    except (DataError, OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise CertifyInputError(
            f"cannot load market manifest {market_spec!r}: {_one_line(exc)}"
        ) from exc
    hashes = _manifest_hashes(path, raw_manifest)
    return MarketSpec(
        market=market,
        label=str(path),
        manifest_path=str(path),
        file_hashes=hashes,
    )


# ------------------------------------------------------------ evidence and report rendering


def build_evidence(
    *,
    target: str,
    market_spec: MarketSpec,
    certificate: Certificate,
    commit: str | None = None,
    costs: str | None = None,
) -> dict[str, object]:
    """Build the ``evidence.json`` payload."""
    per_result: dict[str, dict[str, object]] = {}
    for item in certificate.results:
        per_result[item.probe] = {
            "samples": item.samples,
            "live": item.live,
            "detected": item.detected,
            "errors": item.errors,
            "ci": [item.ci[0], item.ci[1]] if item.ci is not None else None,
        }
    return {
        "target": target,
        "market": market_spec.evidence_value(),
        "r": certificate.r,
        "seed": certificate.seed,
        "costs": costs,
        "commit": commit,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "btforensics_version": btforensics.__version__,
        "results": per_result,
    }


def render_markdown(
    *,
    target: str,
    market_spec: MarketSpec,
    certificate: Certificate,
    baseline: RunRecord,
    findings: Sequence[Finding],
    evidence: Mapping[str, object],
    report_date: str | None = None,
    costs: str | None = None,
) -> str:
    """Render deterministic ASCII Markdown with the eight validation sections in order."""
    market = market_spec.market
    n_crit = sum(1 for f in findings if f.severity == "Critical")
    n_major = sum(1 for f in findings if f.severity == "Major")
    n_minor = sum(1 for f in findings if f.severity == "Minor")

    if n_crit == 0 and n_major == 0:
        gap_note = f" {n_minor} Minor coverage gap(s) recorded (NO-EVIDENCE)." if n_minor else ""
        opinion = (
            f"No causality or ledger defect found at r={certificate.r} (seed={certificate.seed}) "
            f"for {target} on {market_spec.label}.{gap_note} "
            f"Overall verdict: {certificate.verdict}."
        )
    else:
        minor_note = f" ({n_minor} Minor)" if n_minor else ""
        opinion = (
            f"{n_crit} Critical, {n_major} Major findings{minor_note} "
            f"at r={certificate.r} (seed={certificate.seed}) "
            f"for {target} on {market_spec.label}. "
            f"Overall verdict: {certificate.verdict}."
        )

    fees = next((x for x in certificate.results if x.probe == "L2-fees"), None)
    if fees is not None and not costs:
        opinion += " Fee levels were not checked against a schedule (--costs)."
    if baseline.fills and not any(f.fee_total for f in baseline.fills):
        opinion += " This backtest charges no fees."
    if baseline.leverage_allowed:
        opinion += " The record allows leverage, so negative cash was not tested."

    lines: list[str] = ["# Backtest Certification Report"]
    if report_date is not None:
        lines.extend(["", f"Date: {report_date}"])

    # 1. Executive opinion
    lines.extend(["", "## 1. Executive opinion", "", opinion])

    # 2. Scope
    date_span = f" ({market.dates[0]} to {market.dates[-1]})" if market.dates else ""
    lines.extend(
        [
            "",
            "## 2. Scope",
            "",
            f"- Target: {target}",
            f"- Market: {market_spec.label}",
            f"- Bars: {len(market)}{date_span}",
            f"- Symbols: {len(market.symbols)} ({', '.join(market.symbols)})",
            f"- Samples per probe (r): {certificate.r}",
            f"- Seed: {certificate.seed}",
            f"- Cost schedule: {costs if costs is not None else 'none given'}",
            "",
            "| result | verdict | first bar | detail |",
            "|---|---|---|---|",
        ]
    )
    for item in certificate.results:
        first_bar = "-" if item.first_bar is None else str(item.first_bar)
        lines.append(f"| {item.probe} | {item.verdict} | {first_bar} | {_cell(item.detail)} |")

    untested = [item for item in certificate.results if item.verdict == "NO-EVIDENCE"]
    lines.extend(
        [
            "",
            "### Untested (NO-EVIDENCE)",
            "",
            "| result | reason |",
            "|---|---|",
        ]
    )
    if untested:
        for item in untested:
            lines.append(f"| {item.probe} | {_cell(item.detail)} |")
    else:
        lines.append("| - | none |")

    # 3. Findings log
    lines.extend(["", "## 3. Findings log", ""])
    if findings:
        lines.extend(
            [
                "| id | severity | result | verdict | first bar | detail |",
                "|---|---|---|---|---|---|",
            ]
        )
        for finding in findings:
            fb = "-" if finding.first_bar is None else str(finding.first_bar)
            lines.append(
                f"| {finding.id} | {finding.severity} | {finding.result} | "
                f"{finding.verdict} | {fb} | {_cell(finding.detail)} |"
            )
    else:
        lines.append("No findings recorded.")

    # 4. Detection power
    lines.extend(
        [
            "",
            "## 4. Detection power",
            "",
            "| probe | samples | live | detected | errors | exact 95% interval |",
            "|---|---|---|---|---|---|",
        ]
    )
    for item in certificate.results:
        lines.append(
            f"| {item.probe} | {item.samples} | {item.live} | {item.detected} | "
            f"{item.errors} | {_fmt_ci(item.ci)} |"
        )

    lines.extend(
        [
            "",
            _sweep_note(certificate, len(market)),
            "",
            "What a sampled probe can miss on its own: the chance that all its draws skip a leak "
            "that shows on only some bars. Raise --r to shrink it.",
            "",
            "| leak shows on | " + f"r = {certificate.r} | r = {4 * certificate.r} |",
            "|---|---|---|",
        ]
    )
    for share in LEAK_SHARES:
        now = miss_probability(share, certificate.r)
        more = miss_probability(share, 4 * certificate.r)
        lines.append(f"| {share:.0%} of bars | {now:.1%} | {more:.1%} |")

    # 5. Ledger reconciliation
    final_cash = baseline.ledger[-1].cash if baseline.ledger else baseline.initial_cash
    final_equity = baseline.ledger[-1].equity if baseline.ledger else baseline.initial_cash
    total_fees = math.fsum(f.fee_total for f in baseline.fills)
    dividends = math.fsum(amount for _, _, amount in baseline.dividends)
    interest = math.fsum(amount for _, amount in baseline.interest)
    lines.extend(
        [
            "",
            "## 5. Ledger reconciliation",
            "",
            "| item | value |",
            "|---|---|",
            f"| Initial cash | {_fmt_rupees(baseline.initial_cash)} |",
            f"| Final cash | {_fmt_rupees(final_cash)} |",
            f"| Final equity | {_fmt_rupees(final_equity)} |",
            f"| Number of fills | {len(baseline.fills)} |",
            f"| Total fees | {_fmt_rupees(total_fees)} |",
            f"| Dividends credited | {_fmt_rupees(dividends)} |",
            f"| Interest credited | {_fmt_rupees(interest)} |",
        ]
    )

    # 6. Reported metrics vs recomputed
    accepted = accepted_metrics(baseline, market) if baseline.ledger else {}
    lines.extend(
        [
            "",
            "## 6. Reported metrics vs recomputed",
            "",
            "| metric | reported | recomputed | diff | match |",
            "|---|---|---|---|---|",
        ]
    )
    for key in METRIC_KEYS:
        reported = baseline.metrics[key]
        values = accepted.get(key)
        if values is None:
            rec_str, diff_str, match_str = "n/a", "-", "n/a"
        else:
            # Compare with the accepted convention nearest to the report, as M-recompute does.
            recomp = min(values, key=lambda v: abs(v - reported) if math.isfinite(v) else math.inf)
            rec_str = _fmt_num(recomp)
            diff_str = (
                _fmt_num(reported - recomp)
                if math.isfinite(reported) and math.isfinite(recomp)
                else "-"
            )
            match_str = "yes" if metric_matches(reported, values) else "NO"
        lines.append(f"| {key} | {_fmt_num(reported)} | {rec_str} | {diff_str} | {match_str} |")

    # 7. What daily data cannot tell you
    lines.extend(
        [
            "",
            "## 7. What daily data cannot tell you",
            "",
            *DAILY_DATA_LIMITATIONS,
            "",
            'A PASS means "no evidence of a leak at this power", not a proof of correctness. '
            "Black-box perturbation probes cannot detect leaks that read state captured outside "
            "the Market input, nor vendor-adjusted prices that never passed a raw-data check.",
        ]
    )

    # 8. Reproducibility stamp
    lines.extend(["", "## 8. Reproducibility stamp", "", f"- target: {evidence['target']}"])
    market_val = evidence["market"]
    if isinstance(market_val, dict):
        lines.append(f"- market: {market_val.get('manifest', market_spec.label)}")
        files_val = market_val.get("files")
        if isinstance(files_val, dict):
            for name, digest in files_val.items():
                lines.append(f"  - {name}: {digest}")
    else:
        lines.append(f"- market: {market_val}")
    commit_val = evidence["commit"]
    lines.extend(
        [
            f"- r: {evidence['r']}",
            f"- seed: {evidence['seed']}",
            f"- costs: {costs if costs is not None else 'none'}",
            f"- commit: {commit_val if commit_val is not None else 'none'}",
            f"- python_version: {evidence['python_version']}",
            f"- platform: {evidence['platform']}",
            f"- btforensics_version: {evidence['btforensics_version']}",
        ]
    )
    if report_date is not None:
        lines.append(f"- date: {report_date}")

    return "\n".join(lines) + "\n"


def _sweep_note(certificate: Certificate, n: int) -> str:
    """What F-sweep covered, in the words a reader needs to weigh a PASS."""
    done = next((x.samples for x in certificate.results if x.probe == "F-sweep"), 0)
    if done == 0:
        return "F-sweep did not run, so a leak on few bars can slip between the random draws."
    if done < n:
        return (
            f"F-sweep tested {done} of {n} bars. A leak on the other bars is seen only if a "
            "random draw lands on it."
        )
    return (
        f"F-sweep tested all {n} bars, each with later data turned against what really "
        "happened. A leak on a single bar is caught if either future changes what it decided."
    )


def certify_target(
    target: str,
    market_spec: str,
    *,
    r: int = 32,
    seed: int = 0,
    commit: str | None = None,
    report_date: str | None = None,
    costs: str | None = None,
    sweep: int | None = None,
) -> ReportBundle:
    """Resolve target and market, run the certifier, and build the report bundle.

    ``costs`` names a schedule in ``COST_SCHEDULES`` that every fill must at least pay.
    """
    if r < 1:
        raise CertifyInputError(f"--r must be at least 1, got {r}")
    if sweep is not None and sweep < 0:
        raise CertifyInputError(f"--sweep must be 0 or more, got {sweep}")
    backtest = load_target(target)
    resolved = load_market(market_spec)
    if costs is not None and costs not in COST_SCHEDULES:
        raise CertifyInputError(
            f"unknown cost schedule {costs!r}; expected one of {sorted(COST_SCHEDULES)}"
        )
    schedule = COST_SCHEDULES[costs] if costs is not None else None
    try:
        backtest(resolved.market)
    except Exception as exc:  # the target's own failure is an input error, never a verdict
        raise CertifyInputError(
            f"target {target!r} raised {type(exc).__name__} on the unmodified market: "
            f"{_one_line(exc)}"
        ) from exc
    try:
        certificate, baseline = certify_run(
            backtest, resolved.market, r=r, seed=seed, costs=schedule, sweep=sweep
        )
    except NotRepeatable as exc:
        raise CertifyInputError(f"target {target!r}: {_one_line(exc)}") from exc
    except LookupError as exc:
        raise CertifyInputError(f"cost schedule {costs!r}: {_one_line(exc)}") from exc
    findings = extract_findings(certificate.results)
    evidence = build_evidence(
        target=target,
        market_spec=resolved,
        certificate=certificate,
        commit=commit,
        costs=costs,
    )
    markdown = render_markdown(
        target=target,
        market_spec=resolved,
        certificate=certificate,
        baseline=baseline,
        findings=findings,
        evidence=evidence,
        report_date=report_date,
        costs=costs,
    )
    return ReportBundle(
        target=target,
        market_spec=resolved,
        certificate=certificate,
        baseline=baseline,
        findings=findings,
        evidence=evidence,
        markdown=markdown,
    )


def write_report(bundle: ReportBundle, out_dir: Path) -> tuple[Path, Path, Path]:
    """Write ``findings.json``, ``evidence.json``, and ``report.md`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    findings_path = out_dir / "findings.json"
    evidence_path = out_dir / "evidence.json"
    report_path = out_dir / "report.md"
    findings_path.write_text(
        json.dumps([f.to_dict() for f in bundle.findings], indent=2) + "\n",
        encoding="utf-8",
    )
    evidence_path.write_text(
        json.dumps(bundle.evidence, indent=2) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(bundle.markdown, encoding="utf-8")
    return findings_path, evidence_path, report_path
