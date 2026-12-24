# Honest backtests on Backtesting.py 0.6.5

Written by `scripts/real_engine.py --r 32 --seed 0`.

Failed: 17 of 17

| Run | Verdict | Failing checks |
|---|---|---|
| cross, fixed quantity, 0.1% commission | FAIL | M-recompute |
| cross, 95% of equity, 20 + 0.1% commission | FAIL | M-recompute |
| cross, 95% of equity, 0.1% commission | FAIL | M-recompute |
| cross, market 0 | FAIL | M-recompute |
| cross, market 1 | FAIL | M-recompute |
| cross, market 2 | FAIL | M-recompute |
| cross, market 3 | FAIL | M-recompute |
| cross, market 4 | FAIL | M-recompute |
| cross, market 5 | FAIL | M-recompute |
| stops, market 0 | FAIL | M-recompute |
| stops, market 1 | FAIL | M-recompute |
| stops, market 2 | FAIL | M-recompute |
| stops, market 3 | FAIL | M-recompute |
| stops, market 4 | FAIL | M-recompute |
| stops, market 5 | FAIL | M-recompute |
| stops, market 6 | FAIL | M-recompute |
| stops, market 7 | FAIL | M-recompute |

- cross, fixed quantity, 0.1% commission: M-recompute, 2 of 5 metrics differ; cagr reported 0.028979810654978122 vs 0.04227555649028676, sharpe reported 0.6546599635630983 vs 0.6578847966388205.
- cross, 95% of equity, 20 + 0.1% commission: M-recompute, 2 of 5 metrics differ; cagr reported 0.06915665579371422 vs 0.10177436176192665, sharpe reported 0.5327737065768141 vs 0.5353284411133212.
- cross, 95% of equity, 0.1% commission: M-recompute, 2 of 5 metrics differ; cagr reported 0.07216850824440457 vs 0.10627578005426173, sharpe reported 0.5278551879055511 vs 0.5303813177372904.
- cross, market 0: M-recompute, 2 of 5 metrics differ; cagr reported 0.07169477093209276 vs 0.10556737033888479, sharpe reported 0.6364802667790417 vs 0.639527182795614.
- cross, market 1: M-recompute, 2 of 5 metrics differ; cagr reported -0.13134534033967993 vs -0.18461114083815164, sharpe reported -1.4846217575284313 vs -1.4928370107098166.
- cross, market 2: M-recompute, 2 of 5 metrics differ; cagr reported 0.13475053412154736 vs 0.20108265457143507, sharpe reported 0.8524221545487363 vs 0.8563404162225887.
- cross, market 3: M-recompute, 2 of 5 metrics differ; cagr reported 0.04142135151694304 vs 0.060590909444952476, sharpe reported 0.3654021616006644 vs 0.3671870283402261.
- cross, market 4: M-recompute, 2 of 5 metrics differ; cagr reported -0.10397796174333183 vs -0.14711498408576879, sharpe reported -1.1309539056928852 vs -1.1370822569285604.
- cross, market 5: M-recompute, 2 of 5 metrics differ; cagr reported 0.01817659826164908 vs 0.026452494174373623, sharpe reported 0.14175809399203146 vs 0.14246156153075604.
- stops, market 0: M-recompute, 2 of 5 metrics differ; cagr reported -0.06015175820089147 vs -0.08599251902175117, sharpe reported -0.835895192611291 vs -0.8402795450016931.
- stops, market 1: M-recompute, 2 of 5 metrics differ; cagr reported -0.09136513362848142 vs -0.12965909602657755, sharpe reported -1.1564736247411374 vs -1.1626810327376937.
- stops, market 2: M-recompute, 2 of 5 metrics differ; cagr reported 0.10641091262449098 vs 0.15785110014008422, sharpe reported 0.9099507024417736 vs 0.9142094721430096.
- stops, market 3: M-recompute, 2 of 5 metrics differ; cagr reported 0.05292913518798592 vs 0.07761945795448234, sharpe reported 0.5849868345648003 vs 0.5878223207175596.
- stops, market 4: M-recompute, 2 of 5 metrics differ; cagr reported 0.0004760492476723055 vs 0.0006900618476370054, sharpe reported 0.005158013682451056 vs 0.005183924771841931.
- stops, market 5: M-recompute, 2 of 5 metrics differ; cagr reported 0.16181308195472924 vs 0.24282164621286517, sharpe reported 1.341618978398217 vs 1.3476825749469366.
- stops, market 6: M-recompute, 2 of 5 metrics differ; cagr reported 0.08509778786520951 vs 0.12566395786348541, sharpe reported 0.808635503834395 vs 0.8124726806810093.
- stops, market 7: M-recompute, 2 of 5 metrics differ; cagr reported 0.131901607844783 vs 0.1967144978862374, sharpe reported 1.2713955813369058 vs 1.2772501679811565.
