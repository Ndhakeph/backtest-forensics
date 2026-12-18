"""Fetch the case-study universe from Yahoo Finance into gitignored data/raw/.

Run with the optional extra installed:  uv run --extra fetch python scripts/fetch_data.py

What it does, and why:
- Requests daily bars with auto_adjust=False and actions=True. Yahoo still returns those
  OHLC values split-adjusted, so raw prices are rebuilt from the split table
  (btforensics.data.loader.reconstruct_raw). The loader later checks that every split
  shows its jump, so a change in vendor behaviour fails loudly instead of leaking.
- Writes one CSV per symbol, an actions CSV (raw dividends in Rs per share held), and
  data/manifest.json with the source, fetch date, range, row counts, yfinance version and
  a SHA-256 per file. Only the manifest is committed: Yahoo's terms and yfinance's own
  README restrict redistribution, so the data itself never leaves this machine.
- Writes nothing at all if any symbol comes back empty.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

from btforensics.data.loader import Action, Row, raw_dividend, reconstruct_raw, sha256

INDEX = "^NSEI"
SYMBOLS = (
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "INFY.NS",
    "TCS.NS",
    "ITC.NS",
    "LT.NS",
    "HINDUNILVR.NS",
)


def fetch(symbol: str, start: str, end: str) -> tuple[tuple[Row, ...], list[Action]]:
    """Vendor rows (split-adjusted) and vendor actions for one symbol."""
    import yfinance as yf  # optional dependency, imported only here

    frame = yf.Ticker(symbol).history(
        start=start, end=end, interval="1d", auto_adjust=False, actions=True
    )
    if frame.empty:
        raise SystemExit(f"{symbol}: no rows returned; nothing written")
    rows: list[Row] = []
    actions: list[Action] = []
    for ts, rec in frame.iterrows():
        day = ts.date()
        rows.append(
            Row(
                day,
                float(rec["Open"]),
                float(rec["High"]),
                float(rec["Low"]),
                float(rec["Close"]),
                float(rec["Volume"]),
            )
        )
        split = float(rec.get("Stock Splits", 0.0) or 0.0)
        if split:
            actions.append(Action(symbol, "split", day, split))
        dividend = float(rec.get("Dividends", 0.0) or 0.0)
        if dividend:
            actions.append(Action(symbol, "dividend", day, dividend))
    return tuple(rows), actions


def later_splits(symbol: str, end: date) -> list[Action]:
    """Splits on or after ``end`` (exclusive end of the request), from the full history."""
    import yfinance as yf  # optional dependency, imported only here

    out: list[Action] = []
    for ts, ratio in yf.Ticker(symbol).splits.items():
        day = ts.date()
        if day >= end and float(ratio):
            out.append(Action(symbol, "split", day, float(ratio)))
    return out


def write_rows(path: Path, rows: tuple[Row, ...]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "open", "high", "low", "close", "volume"])
        for r in rows:
            w.writerow(
                [
                    r.day.isoformat(),
                    repr(r.open),
                    repr(r.high),
                    repr(r.low),
                    repr(r.close),
                    repr(r.volume),
                ]
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch the case-study universe into data/raw/.")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2026-01-01", help="exclusive, as yfinance treats it")
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args(argv)

    import yfinance as yf

    stage = Path(tempfile.mkdtemp(prefix="btf-fetch-"))
    (stage / "raw").mkdir()
    by_symbol: dict[str, str] = {}
    files: dict[str, dict[str, object]] = {}
    all_actions: list[Action] = []
    for symbol in (*SYMBOLS, INDEX):
        vendor_rows, vendor_actions = fetch(symbol, args.start, args.end)
        splits = [a for a in vendor_actions if a.kind == "split"]
        # Yahoo adjusts history for splits AFTER the requested end too, which the bounded
        # request never reports; undo those as well, or the "raw" series would stay
        # adjusted by them with no split in range for the loader's jump check to catch.
        later = later_splits(symbol, date.fromisoformat(args.end))
        rows = reconstruct_raw(vendor_rows, [*splits, *later])
        all_actions += splits
        all_actions += [
            raw_dividend(a, [*splits, *later]) for a in vendor_actions if a.kind == "dividend"
        ]
        name = f"raw/{symbol.replace('^', '_')}.csv"
        write_rows(stage / name, rows)
        by_symbol[symbol] = name
        files[name] = {
            "rows": len(rows),
            "first": rows[0].day.isoformat(),
            "last": rows[-1].day.isoformat(),
        }
        later_note = f", {len(later)} later splits undone" if later else ""
        print(f"{symbol}: {len(rows)} rows, {len(splits)} splits{later_note}")

    with (stage / "raw/actions.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["symbol", "kind", "date", "value"])
        for a in sorted(all_actions, key=lambda a: (a.symbol, a.day, a.kind)):
            w.writerow([a.symbol, a.kind, a.day.isoformat(), repr(a.value)])
    files["raw/actions.csv"] = {"rows": len(all_actions)}
    for name in files:
        files[name]["sha256"] = sha256(stage / name)

    manifest = {
        "source": "Yahoo Finance via yfinance (auto_adjust=False, splits undone locally)",
        "yfinance": yf.__version__,
        "fetched": datetime.now(timezone.utc).date().isoformat(),
        "start": args.start,
        "end_exclusive": args.end,
        "symbols": list(SYMBOLS),
        "index": INDEX,
        "by_symbol": by_symbol,
        "actions": "raw/actions.csv",
        "files": files,
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "raw").exists():
        shutil.rmtree(args.out / "raw")
    shutil.move(str(stage / "raw"), str(args.out / "raw"))
    shutil.move(str(stage / "manifest.json"), str(args.out / "manifest.json"))
    print(f"wrote {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
