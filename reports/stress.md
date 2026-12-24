# Stress test of the certifier

Written by `scripts/stress.py --r 32 --seed 0`. None of these is a catalogue row. They were written by the certifier's own author while fixing it, so they guard against regressions; they are not a blind test (see `reports/blind-test/`).

- Honest backtests failed: 0 of 132
- Broken backtests caught: 17 of 18

| Broken backtest | Verdict | Failing checks |
|---|---|---|
| same-close leak, flat decisions on every bar | FAIL | D-declared |
| same-close leak, one flat decision | FAIL | D-declared |
| same-open leak, flat decisions | FAIL | D-declared, F-samebar |
| same-open leak, decisions stamped at the close | FAIL | D-declared, F-samebar |
| leaks on 1 bar in 5 | FAIL | F-future, F-samebar, F-truncate |
| leaks on 1 bar in 20 | FAIL | F-samebar, F-truncate |
| leaks on 1 bar in 60 | PASS | - |
| buys what ends higher | FAIL | F-future, F-truncate |
| knows when the sample ends | FAIL | F-truncate |
| stop vetoed by the close | FAIL | F-samebar |
| Sharpe overstated by 1% | FAIL | M-recompute |
| last 10 ledger rows dropped | FAIL | F-truncate, M-recompute |
| 10 ledger rows cut from the middle | FAIL | D-declared, M-recompute |
| invented dividend | FAIL | D-declared, L7-income |
| invented interest | FAIL | D-declared, L7-income |
| split ignored | FAIL | D-declared, L5-position |
| dividend ignored | FAIL | L7-income |
| slippage paid but declared as zero | FAIL | L4-range |

Missed: leaks on 1 bar in 60. This is a power limit: about 5 of 300 bars leak, and 32 draws can miss them.
