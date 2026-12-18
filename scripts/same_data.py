"""Exit 1 unless a fresh fetch matches the committed manifest file by file (SHA-256).

Yahoo can revise history. If it has, the case study would silently run on other data, so
`make reproduce` stops here and names the files that changed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(committed: str, fresh: str) -> int:
    a = json.loads(Path(committed).read_text())["files"]
    b = json.loads(Path(fresh).read_text())["files"]
    changed = sorted(
        k for k in a.keys() | b.keys() if a.get(k, {}).get("sha256") != b.get(k, {}).get("sha256")
    )
    if changed:
        print(f"data changed since the committed manifest: {', '.join(changed)}", file=sys.stderr)
        return 1
    print(f"fresh fetch matches the committed manifest: {len(a)} files, SHA-256 identical")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
