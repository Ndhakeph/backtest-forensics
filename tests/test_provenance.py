"""Provenance guard: no forbidden string, em dash, rupee sign or emoji in the repo.

The forbidden list is private (.private/forbidden.txt, gitignored). Without it, as in CI,
the forbidden-string part is skipped with a visible warning and the hygiene part still runs.
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "check_provenance", ROOT / "scripts" / "check_provenance.py"
)
assert _spec is not None and _spec.loader is not None
cp = importlib.util.module_from_spec(_spec)
sys.modules["check_provenance"] = cp
_spec.loader.exec_module(cp)


def _forbidden() -> list[str] | None:
    forbidden = cp.load_forbidden()
    if forbidden is None:
        warnings.warn("forbidden list absent: forbidden-string scan skipped", stacklevel=2)
    return forbidden


def test_tracked_files_clean() -> None:
    hits = cp.scan_tracked(_forbidden())
    assert not hits, "\n".join(f"{h.where}:{h.line}: {h.rule}" for h in hits)


def test_commit_messages_clean() -> None:
    hits = cp.scan_history(_forbidden())
    assert not hits, "\n".join(f"{h.where}:{h.line}: {h.rule}" for h in hits)


def test_number_matching_respects_digit_boundaries() -> None:
    fake = ["7.5", "Acme"]
    assert cp.scan_text("value 7.5 here", "x", fake)
    assert not cp.scan_text("value 17.5", "x", fake)
    assert not cp.scan_text("value 7.51", "x", fake)
    assert cp.scan_text("ACME corp", "x", fake)


@pytest.mark.parametrize("bad", [f"a {chr(0x2014)} b", f"Rs {chr(0x20B9)} 5", f"ok {chr(0x1F680)}"])
def test_hygiene_rules_fire(bad: str) -> None:
    assert cp.scan_text(bad, "x", None)
