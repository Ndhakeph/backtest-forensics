# Second blind test of the certifier, 24 Dec 2026

The [first blind set](../blind-test/README.md) was spent once its misses had been fixed. A
separate AI session, which had not read the checks or the catalogue, then wrote 46 new
backtests on its own small engine: 30 broken and 16 honest. The cases, the expected verdicts
and the scoring rule were hashed (`heldout2.sha256`) before a single scoring run at 32
samples, seed 0, with the NSE fee schedule on, against commit `4c4221b`.

| | Commit `4c4221b`, blind | After the fixes, no longer blind |
|---|---:|---:|
| Broken backtests caught | **25 of 30** | 30 of 30 |
| Honest backtests accused | **1 of 16** | 0 of 16 |
| Honest backtests left undecided | 3 of 16 | 0 of 16 |

**The first column is the detection figure**, and it includes a false alarm. The exact 95%
interval for 25 of 30 is 65% to 94%. The second column only shows that the fixes work on the
cases that prompted them.

What went wrong, and what changed:

| Case | Got | Why | Now |
|---|---|---|---|
| B21 flow data used before it was published | NO-EVIDENCE | F-aux only multiplied values, so a rule that reads the sign never moved | F-aux also turns the sign; catalogue row R17 |
| B22 quarterly results used before the results date, B04 missing data filled from the next day | NO-EVIDENCE | Same | Same |
| C04, C08 honest use of published data | NO-EVIDENCE | Same | Same; row C11 |
| B20 orders larger than the day's whole volume | PASS | Nothing compared a fill with the bar's volume | L4-range does; row R18 |
| B30 take-profit filled at the day's high | PASS | A target may read the high, and nothing asked whether it filled at its level | F-samebar moves only the high and requires the same price; row R16 |
| C11 honest breakout entry with a resting buy stop | **FAIL** | D-declared took every stop for an exit of the whole position | A stop or target may open or trim a position when a decision stands behind it |
| C13 buy and hold, one decision | NO-EVIDENCE | F-samebar drew bars at random and never hit the one that trades | It draws from the bars that act |

What the set shows beyond the score:

- 13 of the 30 broken cases are new mechanisms, as judged after scoring: 10 were caught.
- B06 (buys the open because the day's high broke out) and B28 (share count uses the fill
  bar's close) were caught by the fill-time rule and missed by both future-only probes. The
  first set held no such case.

Limits: the author had read the README and the engine's public code, whose comments name many
planted bugs. It was an AI model, not a practitioner. Prices are synthetic. The set is spent.

To rerun it, from this folder: `uv run python truth.py`, which checks the labels without the
certifier, then `uv run python score2.py`. The first run's raw output is in
`first-scores.json`. To check the files are the ones that were hashed:
`sha256sum -c heldout2.sha256`.
