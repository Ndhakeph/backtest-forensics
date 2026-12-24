"""``btf``: the command line for ``mutants``, ``certify`` and ``casestudy``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from btforensics.data.loader import DataError
from btforensics.mutants import catalogue
from btforensics.mutants.runner import Row, Summary, render, run_catalogue, summary
from btforensics.report import (
    COST_SCHEDULES,
    CertifyInputError,
    FailOn,
    certify_target,
    should_fail,
    write_report,
)

R_MIN = 16  # at r=2 several seeds mismatch: low-power probes miss, or see no live sample


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="btf", description="Cross-examine a backtest.")
    sub = parser.add_subparsers(dest="command", required=True)
    mutants = sub.add_parser("mutants", help="certify the mutant catalogue")
    mutants.add_argument(
        "--r",
        type=int,
        default=32,
        help=(
            f"samples per probe, at least {R_MIN} (default 32). A row matches only if it "
            "fails exactly its expected probes, and some of those detect a minority of "
            "samples, so too few samples miss them. Measured at r=32: seeds 0 to 14 all exit 0."
        ),
    )
    mutants.add_argument("--seed", type=int, default=0)
    mutants.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count() or 1,
        help="processes to use (default: one per core); the results do not depend on it",
    )
    mutants.add_argument("--only", help="comma-separated ids, e.g. T4,X4")
    mutants.add_argument("--json", type=Path, help="also write rows and summary as JSON")

    cert = sub.add_parser("certify", help="certify a backtest target and write a report")
    cert.add_argument("target", help="callable as 'package.module:function'")
    cert.add_argument(
        "--market",
        required=True,
        help="fixture name in btforensics.engine.fixtures or path to manifest.json",
    )
    cert.add_argument("--out", type=Path, required=True, help="output directory for report files")
    cert.add_argument("--r", type=int, default=32, help="samples per probe (default 32)")
    cert.add_argument("--seed", type=int, default=0, help="PRNG seed (default 0)")
    cert.add_argument(
        "--sweep",
        type=int,
        default=None,
        metavar="BARS",
        help="bars the every-bar scan tests, about two runs each (default all; 0 turns it off)",
    )
    cert.add_argument(
        "--fail-on",
        choices=("critical", "major", "minor"),
        default="major",
        help="minimum finding severity that exits 1 (default major, so any FAIL verdict does)",
    )
    cert.add_argument(
        "--costs",
        choices=sorted(COST_SCHEDULES),
        default=None,
        help="fail fills that pay less than this fee schedule (default: fee levels not checked)",
    )
    cert.add_argument("--commit", default=None, help="commit SHA to record in evidence.json")
    cs = sub.add_parser("casestudy", help="run the pre-registered NSE case study")
    cs.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifest.json"),
        help="path to data manifest JSON (default: data/manifest.json)",
    )
    cs.add_argument(
        "--out",
        type=Path,
        default=Path("reports/case-study"),
        help="output directory for results.json, report.md and waterfall.svg",
    )
    cs.add_argument("--r", type=int, default=32, help="samples per certifier probe (default 32)")
    cs.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    cs.add_argument(
        "--sweep",
        type=int,
        default=256,
        metavar="BARS",
        help="bars the every-bar scan tests per certificate (default 256; 0 turns it off)",
    )
    cs.add_argument("--commit", type=str, default=None, help="git commit hash to record")
    return parser


def _payload(rows: Sequence[Row], s: Summary, r: int, seed: int) -> dict[str, object]:
    return {
        "r": r,
        "seed": seed,
        "rows": [
            {
                "id": x.mutant.id,
                "class": x.mutant.cls,
                "expected": x.mutant.expected,
                "expected_probes": sorted(x.mutant.expected_probes),
                "actual": x.actual,
                "failing": sorted(x.failing),
                "matches": x.matches,
                "probes": [
                    {
                        "probe": p.probe,
                        "verdict": p.verdict,
                        "samples": p.samples,
                        "live": p.live,
                        "detected": p.detected,
                        "errors": p.errors,
                        "first_bar": p.first_bar,
                        "ci": list(p.ci) if p.ci is not None else None,
                    }
                    for p in x.certificate.results
                ],
            }
            for x in rows
        ],
        "summary": {
            "planted": s.planted,
            "caught": s.caught,
            "reviewer_found": list(s.reviewer_found),
            "ablation": [
                {
                    "family": a.family,
                    "probes": list(a.probes),
                    "catches": list(a.catches),
                    "unique": list(a.unique),
                    "still_caught_without": list(a.without),
                }
                for a in s.ablation
            ],
            "survivors_by_design": [i for i, _ in s.survivors_by_design],
            "controls_flagged": list(s.controls_flagged),
            "false_alarms": list(s.false_alarms),
            "mismatches": list(s.mismatches),
        },
    }


def _run_certify(args: argparse.Namespace) -> int:
    fail_on: FailOn = args.fail_on
    try:
        bundle = certify_target(
            args.target,
            args.market,
            r=args.r,
            seed=args.seed,
            commit=args.commit,
            costs=args.costs,
            sweep=args.sweep,
        )
    except CertifyInputError as exc:
        msg = " ".join(str(exc).split())
        print(f"error: {msg}", file=sys.stderr)
        return 2
    _, _, report_path = write_report(bundle, args.out)
    failing = ", ".join(p.probe for p in bundle.certificate.results if p.verdict == "FAIL")
    print(
        f"btf certify: {bundle.certificate.verdict} ({failing or 'nothing failed'}); {report_path}"
    )
    return 1 if should_fail(bundle.findings, fail_on) else 0


def _run_mutants(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    only = [i.strip() for i in args.only.split(",") if i.strip()] if args.only else None
    if only is not None:
        unknown = sorted(set(only) - {m.id for m in catalogue.CATALOGUE})
        if unknown:
            parser.error(f"unknown mutant ids: {', '.join(unknown)}")
    if args.r < R_MIN:
        parser.error(
            f"--r must be at least {R_MIN}, got {args.r}: exact-set matching needs at least "
            f"{R_MIN} samples per probe for low-power probes to fire"
        )
    if args.jobs < 1:
        parser.error(f"--jobs must be at least 1, got {args.jobs}")
    rows = run_catalogue(r=args.r, seed=args.seed, only=only, jobs=args.jobs)
    s = summary(rows)
    print(render(rows, s), end="")
    if args.json is not None:
        args.json.write_text(json.dumps(_payload(rows, s, args.r, args.seed), indent=2) + "\n")
    return 1 if s.mismatches else 0


def _run_casestudy(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.r < 1:
        parser.error(f"--r must be at least 1, got {args.r}")
    if args.sweep < 0:
        parser.error(f"--sweep must be 0 or more, got {args.sweep}")
    manifest: Path = args.manifest
    if not manifest.is_file():
        print(f"btf casestudy: manifest not found: {manifest}", file=sys.stderr)
        return 2
    from btforensics.casestudy import run as run_casestudy

    try:
        payload = run_casestudy(
            manifest,
            args.out,
            r=args.r,
            seed=args.seed,
            commit=args.commit,
            sweep=args.sweep,
        )
    except (DataError, FileNotFoundError) as exc:
        msg = " ".join(str(exc).splitlines())
        print(f"btf casestudy: {msg}", file=sys.stderr)
        return 2
    attr = payload.get("attribution")
    computable = isinstance(attr, dict) and bool(attr.get("computable", False))
    verdict = payload.get("verdict")
    print(f"btf casestudy: verdict={verdict!r}; wrote {args.out}")
    return 0 if computable and verdict != "not computable" else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "certify":
        return _run_certify(args)
    if args.command == "casestudy":
        return _run_casestudy(args, parser)
    return _run_mutants(parser, args)
