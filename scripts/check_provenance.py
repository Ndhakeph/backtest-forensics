"""Provenance and hygiene scanner.

The forbidden list lives only in .private/forbidden.txt, which is gitignored. The scanner
reads it, so the list itself is never published. When the file is absent (as in CI) the
forbidden-string scan is skipped with a visible warning; the hygiene checks (em dashes,
rupee sign, emoji) always run.

Usage:
    python scripts/check_provenance.py --tracked     every tracked file
    python scripts/check_provenance.py --staged      the staged versions of staged files
    python scripts/check_provenance.py --history     every commit message on HEAD
    python scripts/check_provenance.py --msg FILE    one commit message (commit-msg hook)
Exit status is 1 when anything is found.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_FILE = ROOT / ".private" / "forbidden.txt"

# Characters banned from every tracked file and commit message.
EM_DASH = chr(0x2014)
RUPEE = chr(0x20B9)
EMOJI = re.compile(
    "["
    + "".join(
        f"{chr(a)}-{chr(b)}" for a, b in ((0x1F300, 0x1FAFF), (0x2600, 0x27BF), (0x1F000, 0x1F2FF))
    )
    + "]"
)


@dataclass(frozen=True)
class Hit:
    where: str
    line: int
    rule: str


def load_forbidden(path: Path = FORBIDDEN_FILE) -> list[str] | None:
    if not path.exists():
        return None
    return [s.strip() for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def _pattern(term: str) -> re.Pattern[str]:
    # Figures match only as whole numbers, a term "7.5" does not match "17.5" or
    # "7.51". Words match case-insensitively anywhere.
    if re.fullmatch(r"-?[0-9][0-9.]*", term):
        return re.compile(r"(?<![0-9.])" + re.escape(term) + r"(?![0-9])")
    return re.compile(re.escape(term), re.IGNORECASE)


def scan_text(text: str, where: str, forbidden: list[str] | None) -> list[Hit]:
    hits: list[Hit] = []
    patterns = [(i, _pattern(t)) for i, t in enumerate(forbidden or [])]
    for n, line in enumerate(text.splitlines(), start=1):
        for i, pat in patterns:
            if pat.search(line):
                # The term itself is never printed, only its index in the private list.
                hits.append(Hit(where, n, f"forbidden[{i}]"))
        if EM_DASH in line:
            hits.append(Hit(where, n, "em dash"))
        if RUPEE in line:
            hits.append(Hit(where, n, "rupee sign (write Rs)"))
        if EMOJI.search(line):
            hits.append(Hit(where, n, "emoji"))
    return hits


def _toplevel() -> Path:
    # Git operations act on the checkout the command runs in (a worktree included). The
    # forbidden list is still read from this script's own repository, the only copy.
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], check=True, capture_output=True, text=True
    ).stdout
    return Path(out.strip())


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=_toplevel(), check=True, capture_output=True, text=True
    ).stdout


def _decode(blob: bytes) -> str | None:
    try:
        return blob.decode("utf-8")
    except UnicodeDecodeError:
        return None  # binary file, such as a PNG figure


def scan_tracked(forbidden: list[str] | None) -> list[Hit]:
    hits: list[Hit] = []
    for name in _git("ls-files", "-z").split("\0"):
        if not name:
            continue
        path = _toplevel() / name
        if not path.is_file():
            continue
        text = _decode(path.read_bytes())
        if text is not None:
            hits += scan_text(text, name, forbidden)
    return hits


def scan_staged(forbidden: list[str] | None) -> list[Hit]:
    hits: list[Hit] = []
    names = _git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split("\0")
    for name in names:
        if not name:
            continue
        blob = subprocess.run(
            ["git", "show", f":{name}"], cwd=_toplevel(), check=True, capture_output=True
        ).stdout
        text = _decode(blob)
        if text is not None:
            hits += scan_text(text, f"(staged) {name}", forbidden)
    return hits


def scan_history(forbidden: list[str] | None) -> list[Hit]:
    hits: list[Hit] = []
    log = _git("log", "--format=%H%x00%an <%ae>%n%B%x1e")
    for record in log.split("\x1e"):
        record = record.strip("\n")
        if not record:
            continue
        sha, _, body = record.partition("\x00")
        hits += scan_text(body, f"commit {sha[:7]}", forbidden)
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--tracked", action="store_true")
    group.add_argument("--staged", action="store_true")
    group.add_argument("--history", action="store_true")
    group.add_argument("--msg", type=Path)
    args = parser.parse_args(argv)

    forbidden = load_forbidden()
    if forbidden is None:
        print("WARNING: .private/forbidden.txt absent; forbidden-string scan skipped.")

    if args.tracked:
        hits = scan_tracked(forbidden)
    elif args.staged:
        hits = scan_staged(forbidden)
    elif args.history:
        hits = scan_history(forbidden)
    else:
        # Git comment lines (starting with #) are stripped from the final message.
        lines = args.msg.read_text(encoding="utf-8").splitlines()
        text = "\n".join(line for line in lines if not line.startswith("#"))
        hits = scan_text(text, "commit message", forbidden)

    for h in hits:
        print(f"{h.where}:{h.line}: {h.rule}")
    print(f"provenance: {len(hits)} hit(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
