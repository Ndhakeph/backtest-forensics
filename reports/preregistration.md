# Pre-registration: naive versus audited backtest on NSE large caps

Committed on 18 Dec 2026, before any metric is computed on real data. Every number in
`reports/case-study/` is produced by `btf casestudy` from the data named in
`data/manifest.json`, and that report cites this file's commit hash. A change to this
file after that point is an amendment: dated, explained, and listed in the report.

## Data
- Traded universe: RELIANCE, HDFCBANK, ICICIBANK, INFY, TCS, ITC, LT and HINDUNILVR
  (NSE, Yahoo symbols with the .NS suffix). The Nifty 50 index (^NSEI) is a reference
  series only, never traded.
- Range: 2010-01-01 to 2025-12-31, daily. The calendar is the set of days every traded
  symbol has. Index gaps never remove a trading day; the last index print is carried
  forward with the time it printed.
- Source: Yahoo Finance via yfinance 1.7.0, auto_adjust=False. Yahoo still returns
  split-adjusted OHLC, so raw prices are rebuilt from the split table, and the loader
  rejects any series that does not jump at a known split.
- Survivorship bias: these are today's large caps, chosen with hindsight. Every return
  below is biased upward by that choice, and the report says so next to each headline.
- Risk-free rate: a constant 6.5% a year, credited daily on idle cash and subtracted in
  excess returns. Sensitivity: 5.0% and 8.0%. The 91-day T-bill series is not used.

## Strategy grid (N = 15 declared trials)
- MA crossover, fast {5, 10, 20} x slow {50, 100, 200}: 9 variants.
- 12-1 cross-sectional momentum, top-k {2, 3}, rebalanced every 21 bars: 2 variants.
- RSI(14) mean reversion, entry {25, 30} x exit {50, 60}: 4 variants.

Every variant arms a 5% stop and a 10% target in both configurations below: the stops
are part of the strategy, not a defect. Every variant run is counted. No other variant
will be run on this data.

## The two configurations
- **Audited:** the reference engine (next-open fills, gap-aware stops, causal
  adjustment, true annualisation by 252) with the dated NSE delivery cost model.
- **Naive:** the audited configuration with six defects switched on:
  - T3, full-sample z-score;
  - T5, full-sample back adjustment;
  - T6, risk-free rate dated to the auction;
  - X1, a stop that gaps fills at the stop price;
  - COSTS, brokerage only at Rs 20 per order, no statutory charges;
  - M1, annualisation with 365 on trading days.

Declared k = 6. Measured on a synthetic 1,000-bar market with a split and a dividend
(one variant per family), T3, T5 and T6 change no decision's economics. No strategy
here reads a z-score, the rate is constant, and every signal ignores a uniform price
scale. They stay in the factorial and must come out as exactly zero (the null-player
property of Shapley values). On real data they are reported at whatever value they
take. M1 changes the reported Sharpe and never the money.

Option (b), replacing T6 with X3 (fills on the adjusted series), was considered and
rejected. X3 fills at the adjusted price but marks at the raw close. That mismatch is a
certifier test case, not something a careless backtest does. On the synthetic market it
dominated the attribution with an artefact.

## Selection and procedure
1. Run all 15 variants under the naive configuration. Select the one with the highest
   Sharpe as the naive backtest reports it (ties: first in the order above).
2. Certify the selected variant under the naive configuration (r = 32, seed 0). Report
   every failing probe. The expected outcome is a FAIL, but no specific probe list is
   promised.
3. Run the 2^6 factorial over the six defects on the selected variant, from audited
   (no defect) to naive (all six). Use two responses:
   - **primary:** the Sharpe the backtest reports about itself, because the question is
     why the naive backtest reported what it did;
   - **secondary:** the annualised log return recomputed from the ledger with 252, which
     is what was actually earned.

   Report Shapley values computed two ways, all pairwise interactions, and the null
   factors.
4. Run all 15 variants under the audited configuration and report the selected
   variant's audited metrics.

## Verdict metrics and thresholds (fixed now)
- **DSR:** above 0.95 at N = 15, using the variance of the 15 audited annualised Sharpes.
  Sensitivity: N_eff by participation ratio and by equicorrelation; V x {0.5, 1, 2}.
- **PBO:** below 0.5 by CSCV with S = 10 on the 15 audited daily excess-return series,
  T trimmed from the start to a multiple of S. Sensitivity: S in {8, 12, 16}.
- **PSR and MinTRL:** PSR(0), and MinTRL at alpha 0.05.
- **Bootstrap:** a stationary-bootstrap 95% CI on the annualised Sharpe, mean block 20,
  B = 2000, seed 0.
- **Lo's eta:** reported as a diagnostic.
- **Intrabar:** the best and worst readings of the selected variant's stop and target
  bars.

Verdict: "evidence of edge after costs" only if the DSR threshold and the PBO threshold
both pass. Otherwise "no evidence of edge after costs". The verdict is reported whatever
it says.

## Always reported, whatever the outcome
- the naive headline and the certificate's findings;
- the full attribution, including the null factors;
- every audited metric and its sensitivity;
- the limitations:
  - survivorship;
  - the constant risk-free rate;
  - daily bars only;
  - no auctions, circuit limits or T+1 settlement mechanics;
  - the fee reconciliation invariant is not implemented.

## Amendments (before any real-data run)
- 18 Dec 2026, clarifications, no change of design:
  - **Deflation Sharpe:** every Sharpe in the deflation section (the 15 audited
    Sharpes, their variance, PSR, MinTRL, DSR, the bootstrap) uses the sample standard
    deviation (ddof 1) of daily excess returns. The naive headline is the Sharpe the
    engine reports.
  - **No-trade variants:** a variant that never trades stays in the PBO matrix as a
    legitimate trial (Sharpe 0 in every split).
  - **Missing metric:** if DSR or PBO(S = 10) cannot be computed, the verdict reads "not
    computable", never "no evidence".
- 18 Dec 2026, engine, cost and data fixes from an independent review, made before any
  real-data metric:
  - same-day split and dividend ordering;
  - sizing when the order exceeds cash;
  - pre-July-2020 Maharashtra stamp duty rounding up;
  - the split-jump check scaled to the split size;
  - the CSCV noise floor;
  - RSI on flat prices.

## Amendments (after the 18 Dec 2026 run)
- 24 Dec 2026, a stricter certifier; no change to the universe, grid, selection rule,
  engine, costs, thresholds or verdict:
  - ten invariants instead of eight, so the fee check that this document listed as not
    implemented now exists (L2-fees), and dividends and interest are recomputed (L7-income);
  - the naive winner is certified against the dated fee schedule, so its certificate can
    show the COSTS defect as well;
  - the audited configuration of the same variant gets its own certificate.

  Rerun on 24 Dec 2026 at commit b72ad92, on the same data files (SHA-256 in
  `data/manifest.json`). The verdict and every Sharpe, attribution, DSR and PBO figure match
  the first run (commit 5a6f686) to rounding error. The naive certificate gains L2-fees, and
  the audited one passes every check.
