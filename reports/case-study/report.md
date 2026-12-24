# Case Study Report: Naive vs Audited Backtest

- Manifest: `data/manifest.json` (SHA-256: `f0fc4a41ab5485dd043be42c5f6fd0274a729af007b4256a5aca5436c564b212`)
- Commit: `38008d5`
- Range: 2010-01-04 to 2025-12-31 (3949 trading days)
- Grid size: N = 15 declared variants; certifier r = 32, seed = 0; baseline rf = 6.50%

## Verdict

**Verdict: no evidence of edge after costs**

- DSR (declared N = 15): 0.6488 (threshold > 0.95)
- PBO (CSCV, S = 10): 0.0516 (threshold < 0.50)
- Survivorship note: the traded universe is chosen with hindsight, so every return in this report is biased upward by survivorship.

## Naive headline

- Selected winner: `rsi_30_60` (rsi14(30,60))
- Naive reported Sharpe: 1.0133
- Recomputed annualised log return: 0.1802
- Survivorship note: this headline return is biased upward by survivorship.

| Variant | Strategy | Naive reported Sharpe |
|---|---|---:|
| ma_5_50 | ma(5,50) | 0.2713 |
| ma_5_100 | ma(5,100) | 0.0778 |
| ma_5_200 | ma(5,200) | 0.2965 |
| ma_10_50 | ma(10,50) | 0.0377 |
| ma_10_100 | ma(10,100) | 0.2374 |
| ma_10_200 | ma(10,200) | 0.4190 |
| ma_20_50 | ma(20,50) | 0.1101 |
| ma_20_100 | ma(20,100) | 0.3697 |
| ma_20_200 | ma(20,200) | 0.4546 |
| mom_top2 | mom12-1(top2) | 0.3425 |
| mom_top3 | mom12-1(top3) | 0.6116 |
| rsi_25_50 | rsi14(25,50) | 0.4355 |
| rsi_25_60 | rsi14(25,60) | 0.5213 |
| rsi_30_50 | rsi14(30,50) | 0.6975 |
| rsi_30_60 | rsi14(30,60) | 1.0133 |

## Certificate

- Overall verdict: **FAIL** (r = 32, seed = 0)
- Failing probes/invariants: F-future, F-sweep, L2-fees, L4-range, M-recompute

| Probe | Verdict | Detected / Live | Samples | Errors | First bar | Detail |
|---|---|---:|---:|---:|---:|---|
| F-future | FAIL | 13/32 | 32 | 0 | 14 | detected/live by kind: nan 7/7, reverse 0/6, shuffle 0/8, x100 0/4, zero 6/7 |
| F-truncate | PASS | 0/32 | 32 | 0 | - | detected/live by kind: cut 0/32 |
| F-samebar | PASS | 0/32 | 32 | 0 | - | detected/live by kind: a 0/27, b 0/27, c 0/23, d 0/23 |
| F-aux | PASS | 0/16 | 32 | 0 | - | detected/live by kind: rf 0/16 |
| F-actions | PASS | 0/32 | 32 | 0 | - | detected/live by kind: alter 0/15, drop 0/17 |
| F-sweep | FAIL | 67/256 | 256 | 0 | 14 | 256 of 3949 bars tested; detected/live by kind: close 0/256, exit 4/18, open 67/256 |
| L1-cash | PASS | 0/3949 | 3949 | 0 | - | 0 of 3949 break |
| L2-fees | FAIL | 2340/4899 | 4899 | 0 | 15 | 2340 of 4899 break; LT.NS bar 15: charged 20.00, the schedule asks 1392.98 |
| L3-solvency | PASS | 0/3949 | 3949 | 0 | - | 0 of 3949 break; lowest cash 1.5714626234786822 |
| L4-range | FAIL | 31/4899 | 4899 | 0 | 401 | 31 of 4899 break; INFY.NS bar 401 stop fills at 2376.1875, better than the open 2351.0 |
| L5-position | PASS | 0/3949 | 3949 | 0 | - | 0 of 3949 break |
| L6-adverse | PASS | 0/4899 | 4899 | 0 | - | 0 of 4899 break |
| L7-income | PASS | 0/3981 | 3981 | 0 | - | 0 of 3981 break |
| L-equity | PASS | 0/3949 | 3949 | 0 | - | 0 of 3949 break |
| M-recompute | FAIL | 3/5 | 5 | 0 | - | 3 of 5 metrics differ; cagr reported 0.29824713855496077 vs 0.19746595065119737, sharpe reported 1.01332326389257 vs 0.7302000296853385 or 0.7301075700420826, ann_factor reported 365.0 vs 252.0 |
| D-declared | PASS | 0/4899 | 4899 | 0 | - | 0 of 4899 break |

## Certificate of the audited configuration

- Overall verdict: **PASS** (r = 32, seed = 0)
- Failing probes/invariants: none

| Probe | Verdict | Detected / Live | Samples | Errors | First bar | Detail |
|---|---|---:|---:|---:|---:|---|
| F-future | PASS | 0/32 | 32 | 0 | - | detected/live by kind: nan 0/7, reverse 0/6, shuffle 0/8, x100 0/4, zero 0/7 |
| F-truncate | PASS | 0/32 | 32 | 0 | - | detected/live by kind: cut 0/32 |
| F-samebar | PASS | 0/32 | 32 | 0 | - | detected/live by kind: a 0/27, b 0/27, c 0/23, d 0/23 |
| F-aux | PASS | 0/16 | 32 | 0 | - | detected/live by kind: rf 0/16 |
| F-actions | PASS | 0/32 | 32 | 0 | - | detected/live by kind: alter 0/15, drop 0/17 |
| F-sweep | PASS | 0/256 | 256 | 0 | - | 256 of 3949 bars tested; detected/live by kind: close 0/256, exit 0/22, open 0/256 |
| L1-cash | PASS | 0/3949 | 3949 | 0 | - | 0 of 3949 break |
| L2-fees | PASS | 0/4848 | 4848 | 0 | - | 0 of 4848 break |
| L3-solvency | PASS | 0/3949 | 3949 | 0 | - | 0 of 3949 break; lowest cash 0.6655823832538231 |
| L4-range | PASS | 0/4848 | 4848 | 0 | - | 0 of 4848 break |
| L5-position | PASS | 0/3949 | 3949 | 0 | - | 0 of 3949 break |
| L6-adverse | PASS | 0/4848 | 4848 | 0 | - | 0 of 4848 break |
| L7-income | PASS | 0/3981 | 3981 | 0 | - | 0 of 3981 break |
| L-equity | PASS | 0/3949 | 3949 | 0 | - | 0 of 3949 break |
| M-recompute | PASS | 0/5 | 5 | 0 | - | 0 of 5 metrics differ |
| D-declared | PASS | 0/4848 | 4848 | 0 | - | 0 of 4848 break |

## Attribution

### Primary response (`reported_sharpe`)

- Audited `v(none)`: 0.502529
- Naive `v(all)`: 1.013323
- Total change `v(all) - v(none)`: +0.510794
- Sum of Shapley values `sum(phi)`: +0.510794
- Max |phi_perm - phi_div|: 5.551e-17
- Higher-order L1 mass (|S| >= 3): 0.000217
- Null factors: T3, T5, T6

| Factor | Shapley phi (perm) | Shapley phi (div) | Main effect | Null |
|---|---:|---:|---:|---|
| T3 | +0.000000 | +0.000000 | +0.000000 | yes |
| T5 | +0.000000 | +0.000000 | +0.000000 | yes |
| T6 | +0.000000 | +0.000000 | +0.000000 | yes |
| X1 | +0.067825 | +0.067825 | +0.060617 | no |
| COSTS | +0.183507 | +0.183507 | +0.165825 | no |
| M1 | +0.259462 | +0.259462 | +0.235874 | no |

| Pairwise interaction | Harsanyi dividend |
|---|---:|
| T3 : T5 | +0.000000 |
| T3 : T6 | +0.000000 |
| T3 : X1 | +0.000000 |
| T3 : COSTS | +0.000000 |
| T3 : M1 | +0.000000 |
| T5 : T6 | +0.000000 |
| T5 : X1 | +0.000000 |
| T5 : COSTS | +0.000000 |
| T5 : M1 | +0.000000 |
| T6 : X1 | +0.000000 |
| T6 : COSTS | +0.000000 |
| T6 : M1 | +0.000000 |
| X1 : COSTS | +0.001230 |
| X1 : M1 | +0.013043 |
| COSTS : M1 | +0.033990 |

### Secondary response (`ann_log_return`)

- Audited `v(none)`: 0.139626
- Naive `v(all)`: 0.180208
- Total change `v(all) - v(none)`: +0.040582
- Sum of Shapley values `sum(phi)`: +0.040582
- Max |phi_perm - phi_div|: 0.000e+00
- Higher-order L1 mass (|S| >= 3): 0.000000
- Null factors: T3, T5, T6, M1

| Factor | Shapley phi (perm) | Shapley phi (div) | Main effect | Null |
|---|---:|---:|---:|---|
| T3 | +0.000000 | +0.000000 | +0.000000 | yes |
| T5 | +0.000000 | +0.000000 | +0.000000 | yes |
| T6 | +0.000000 | +0.000000 | +0.000000 | yes |
| X1 | +0.010661 | +0.010661 | +0.010627 | no |
| COSTS | +0.029921 | +0.029921 | +0.029887 | no |
| M1 | +0.000000 | +0.000000 | +0.000000 | yes |

| Pairwise interaction | Harsanyi dividend |
|---|---:|
| T3 : T5 | +0.000000 |
| T3 : T6 | +0.000000 |
| T3 : X1 | +0.000000 |
| T3 : COSTS | +0.000000 |
| T3 : M1 | +0.000000 |
| T5 : T6 | +0.000000 |
| T5 : X1 | +0.000000 |
| T5 : COSTS | +0.000000 |
| T5 : M1 | +0.000000 |
| T6 : X1 | +0.000000 |
| T6 : COSTS | +0.000000 |
| T6 : M1 | +0.000000 |
| X1 : COSTS | +0.000068 |
| X1 : M1 | +0.000000 |
| COSTS : M1 | +0.000000 |

## Audited metrics and sensitivities

- Survivorship note: all audited returns below remain biased upward by survivorship.
- Selected winner: `rsi_30_60` (active)
- Annualised Sharpe (sample): 0.5025
- Per-period Sharpe: 0.0317
- Annualised log return: 0.1396
- Total return: 7.9176
- CAGR: 0.1498
- Max drawdown: 0.3633
- Skewness: 0.0146; raw kurtosis: 9.3506
- PSR(0): 0.9765
- MinTRL (alpha = 0.05): 2705.9 days (10.74 yr)
- Trial annualised Sharpe variance V: 0.052543
- DSR (declared N = 15): 0.6488
- Stationary bootstrap 95% CI (mean block 20, B = 2000): [0.0382, 0.9872]
- Lo's eta(252): 20.5180 (eta / sqrt(252) = 1.2925; Lo-adjusted Sharpe = 0.6494)
- Intrabar ambiguous bars: 0

### Intrabar bounds

| Metric | Low | High |
|---|---:|---:|
| total_return | 7.9176 | 7.9176 |
| cagr | 0.1498 | 0.1498 |
| sharpe | 0.5025 | 0.5025 |
| max_drawdown | 0.3633 | 0.3633 |
| ann_factor | 252.0000 | 252.0000 |

### DSR sensitivity

| N definition | N_eff | V multiplier | DSR |
|---|---:|---:|---:|
| declared | 15.000 | 0.50 | 0.8029 |
| declared | 15.000 | 1.00 | 0.6488 |
| declared | 15.000 | 2.00 | 0.3886 |
| participation | 2.287 | 0.50 | 0.9427 |
| participation | 2.287 | 1.00 | 0.9205 |
| participation | 2.287 | 2.00 | 0.8787 |
| equicorrelation | 6.911 | 0.50 | 0.8649 |
| equicorrelation | 6.911 | 1.00 | 0.7693 |
| equicorrelation | 6.911 | 2.00 | 0.5864 |

### PBO sensitivity (CSCV)

| S | Trimmed rows | Active strategies | Combinations | PBO | Note |
|---:|---:|---:|---:|---:|---|
| 8 | 3944 | 15 | 70 | 0.0143 |  |
| 10 | 3940 | 15 | 252 | 0.0516 |  |
| 12 | 3948 | 15 | 924 | 0.1006 |  |
| 16 | 3936 | 15 | 12870 | 0.0994 |  |

### Risk-free rate sensitivity

| Annual rf | Audited Sharpe | Annualised log return | Status |
|---:|---:|---:|---|
| 5.00% | 0.5493 | 0.1331 | ok |
| 6.50% | 0.5025 | 0.1396 | ok |
| 8.00% | 0.4554 | 0.1461 | ok |

### Audited grid (all 15 variants)

| Variant | Strategy | Audited Sharpe | Annualised log return | Status |
|---|---|---:|---:|---|
| ma_5_50 | ma(5,50) | -0.2105 | 0.0160 | ok |
| ma_5_100 | ma(5,100) | -0.2939 | 0.0040 | ok |
| ma_5_200 | ma(5,200) | -0.0986 | 0.0381 | ok |
| ma_10_50 | ma(10,50) | -0.3639 | -0.0074 | ok |
| ma_10_100 | ma(10,100) | -0.1565 | 0.0260 | ok |
| ma_10_200 | ma(10,200) | 0.0223 | 0.0556 | ok |
| ma_20_50 | ma(20,50) | -0.2997 | 0.0021 | ok |
| ma_20_100 | ma(20,100) | -0.0543 | 0.0416 | ok |
| ma_20_200 | ma(20,200) | 0.0337 | 0.0574 | ok |
| mom_top2 | mom12-1(top2) | -0.0447 | 0.0369 | ok |
| mom_top3 | mom12-1(top3) | 0.1620 | 0.0780 | ok |
| rsi_25_50 | rsi14(25,50) | 0.0737 | 0.0654 | ok |
| rsi_25_60 | rsi14(25,60) | 0.1534 | 0.0766 | ok |
| rsi_30_50 | rsi14(30,50) | 0.2077 | 0.0855 | ok |
| rsi_30_60 | rsi14(30,60) | 0.5025 | 0.1396 | ok |

## Calendar

- Common trading days: 3949 (2010-01-04 to 2025-12-31)
- Dates dropped because not every traded series has them: 0
- Index `^NSEI` gaps carried forward: 20

## Limitations

- Survivorship: the universe consists of today's large caps chosen with hindsight, biasing all returns upward.
- Constant risk-free rate: 6.5% default with 5.0% and 8.0% sensitivity; the 91-day T-bill series is not used.
- Daily bars only: intraday stop/target ordering is not observed and is bounded by the intrabar interval.
- Market microstructure omitted: no opening/closing auctions, circuit limits, or T+1 settlement mechanics.
