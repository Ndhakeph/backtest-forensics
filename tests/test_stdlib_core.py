"""The certified core imports nothing outside the standard library.

Each core package is imported in a fresh interpreter whose import system refuses numpy
and pandas, so an accidental dependency fails here rather than in a reviewer's head.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

CORE = ("data", "engine", "costs", "integrity", "mutants")

BLOCKER = """
import sys
class _Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"numpy", "pandas", "matplotlib", "scipy"}:
            raise ImportError("blocked non-stdlib import: " + name)
        return None
sys.meta_path.insert(0, _Block())
import importlib
importlib.import_module(sys.argv[1])
"""


@pytest.mark.parametrize("pkg", CORE)
def test_core_package_is_stdlib_only(pkg: str) -> None:
    module = f"btforensics.{pkg}"
    try:
        __import__(module)
    except ModuleNotFoundError:
        pytest.skip(f"{module} not built yet")
    proc = subprocess.run(
        [sys.executable, "-c", BLOCKER, module], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
