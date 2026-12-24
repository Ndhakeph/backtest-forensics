# The certifier on an engine this project did not write

[Backtesting.py](https://github.com/kernc/backtesting.py) is a widely used Python backtest
library. `scripts/real_engine.py` runs honest strategies on it and certifies the result.

**The first result was bad.** At commit `4c4221b`, 10 of 10 honest runs on the current
release (0.6.6) were failed. All ten were false alarms on M-recompute: the library computes
its Sharpe ratio from a compounded annual return and its CAGR over calendar years, and the
certifier accepted only its own definitions.

| Release | At `4c4221b` | Now |
|---|---|---|
| 0.6.6, current | 10 of 10 honest runs failed | [0 of 17 fail](backtesting-0.6.6.md) |
| 0.6.5 | same | [17 of 17 fail](backtesting-0.6.5.md), and the library is at fault |

What changed:

- A record can now declare which published convention its Sharpe and CAGR follow
  (`RunRecord.conventions`). A declared convention replaces the default one. It excuses
  nothing else, and an unknown name fails.
- A stop, then a new entry at the same bar's close, is two honest trades. Three checks
  mistook the pair for a partial exit or a leak.
- The library books a fill at the close only when it moves on to the next bar, so data that
  end at that close show no fill. F-truncate no longer reads that as a change.

**Release 0.6.5 has a real bug, and it now stands out.** It divides calendar days by 252
trading days to get years, so it reports a CAGR of 2.9% where its own equity curve compounds
at 4.2% a year (first run in the report). Its Sharpe is off by about 0.5% because an empty
first return is counted as a zero. The maintainers fixed both in 0.6.6. I knew about the CAGR
bug before this run; the Sharpe slip I learned from it.

Limits: one symbol, long only, synthetic prices, two strategies. The library exposes neither
cash nor a fee per fill, so L-equity and L2-fees test the adapter and not the library. An
order the library dropped without a word (its issue 1273, fixed in 0.6.5) is not named by any
check: a decision that never fills looks the same as one the cash could not pay for.

To rerun: `uv run --with backtesting==0.6.6 python scripts/real_engine.py`.
