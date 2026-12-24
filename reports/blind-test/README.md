# Blind test of the certifier, 24 Dec 2026

The mutant catalogue is written by the people who write the checks, so a perfect score on it
says little about defects nobody planned for. This test asks the harder question.

A separate AI session that had not worked on the certifier wrote 22 backtests: 15 broken and
7 honest. The file was hashed (`heldout.sha256`) before any of them was scored, then scored
once at 32 samples, seed 0, against commit `a9b49d1`.

| | Commit `a9b49d1`, blind | After the fixes, no longer blind |
|---|---:|---:|
| Broken backtests caught | 11 of 15 | 14 of 15 |
| Honest backtests failed | 0 of 7 | 0 of 7 |

**The first column is the detection figure.** The second only shows that the fixes work on
the cases that prompted them.

What got through, and what changed:

| Case | Why it passed | Now |
|---|---|---|
| H18, dividends credited twice over | Cash was checked against the record's own dividend list, never against the market's | L7-income recomputes them; catalogue row R7 |
| H16, claims 5 bps of slippage and pays none | L6-adverse only looked for favourable fills | L6-adverse requires the declared slippage; row R8 |
| H19, no fees at all | Fee levels were never compared with anything | L2-fees compares them with a schedule, but only when you pass `--costs`; row R9. The script passes none, so H19 still reads PASS |
| H13, leaks on month starts only | 32 draws happened to miss the few leaking bars | F-sweep tests every bar and finds all 13 that leak (since the second round of fixes, 24 Dec) |

One more thing the set shows: every timing leak it caught was also caught by F-future, the
common check. It holds no case that only the fill-time rule can see.

The set is spent. The next detection figure comes from the [second blind test](../blind-test-2/README.md).

To rerun it: `uv run python reports/blind-test/heldout.py 1`. To check the file is the one
that was hashed: `cd reports/blind-test && sha256sum -c heldout.sha256`.
