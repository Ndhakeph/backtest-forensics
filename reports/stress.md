# Stress test of the certifier

Written by `scripts/stress.py --r 32 --seed 0`. None of these is a catalogue row. They were written by the certifier's own author while fixing it, so they guard against regressions; they are not a blind test (see `reports/blind-test/`).

- Honest backtests failed: 0 of 172
- Broken backtests caught: 20 of 20

| Broken backtest | Verdict | Failing checks |
|---|---|---|
| same-close leak, flat decisions on every bar | FAIL | D-declared |
| same-close leak, one flat decision | FAIL | D-declared |
| same-open leak, flat decisions | FAIL | D-declared, F-samebar, F-sweep |
| same-open leak, decisions stamped at the close | FAIL | D-declared, F-samebar, F-sweep |
| leaks on 1 bar in 5 | FAIL | F-future, F-samebar, F-sweep, F-truncate |
| leaks on 1 bar in 20 | FAIL | F-samebar, F-sweep, F-truncate |
| leaks on 1 bar in 60 | FAIL | F-samebar, F-sweep |
| leaks on 1 bar in 250 | FAIL | F-sweep |
| leaks 10 bars ahead on 1 bar in 60 | FAIL | F-future, F-sweep, F-truncate |
| buys what ends higher | FAIL | F-future, F-sweep, F-truncate |
| knows when the sample ends | FAIL | F-sweep, F-truncate |
| stop vetoed by the close | FAIL | F-samebar, F-sweep |
| Sharpe overstated by 1% | FAIL | M-recompute |
| last 10 ledger rows dropped | FAIL | D-declared, F-sweep, F-truncate, L-equity, M-recompute |
| 10 ledger rows cut from the middle | FAIL | D-declared, L-equity, M-recompute |
| invented dividend | FAIL | D-declared, L7-income |
| invented interest | FAIL | D-declared, L7-income |
| split ignored | FAIL | D-declared, L5-position |
| dividend ignored | FAIL | L7-income |
| slippage paid but declared as zero | FAIL | L4-range |
