"""Two ready-made targets for ``btf certify``, so the quickstart needs no code.

- ``reference``: RSI(14) mean reversion on the reference engine (decide at the close,
  fill at the next open, dated NSE costs). It should certify PASS.
- ``same_open_leak``: the same strategy, but each order fills at the open of the bar
  whose close it was decided on: the decision reads a price printed after its own
  execution. Bar-indexed future checks cannot see this; the fill-time rule can.

    btf certify btforensics.examples:reference --market fixture_gbm --out out/clean
    btf certify btforensics.examples:same_open_leak --market fixture_gbm --out out/leak
"""

from __future__ import annotations

from btforensics.engine import ExecutionConfig, make_backtest
from btforensics.engine.strategies import RSIReversion

reference = make_backtest(RSIReversion(30, 60))
same_open_leak = make_backtest(RSIReversion(30, 60), ExecutionConfig(fill_timing="same_open"))
