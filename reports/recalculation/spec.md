# Recalculation specification

Every input is synthetic. Files are in `data/`. Put each result in `answers.json` under the key with the same name. Give full double precision unless a section says otherwise.

Conventions: a year is 252 days. "Sample" standard deviation or variance divides by n - 1. Skewness and kurtosis use population moments (divide by n), and kurtosis is raw (3 for a normal distribution). All returns are already in excess of the risk-free rate.

## A. One return series (`returns.csv`)

- `sharpe_per_period`: mean over sample standard deviation. `sharpe_annual`: that times sqrt(252).
- `skew`, `raw_kurtosis`.
- `psr_vs_0`, `psr_vs_0.5_annual`: Probabilistic Sharpe Ratio (Bailey and Lopez de Prado, 2012), against a true annual Sharpe of 0 and of 0.5. Work in per-day units.
- `min_track_record_days`: Minimum Track Record Length (same paper) at 95% confidence against a Sharpe of 0. Do not round.
- `lo_adjusted_sharpe_q252`, `lo_adjusted_sharpe_q21`: the Sharpe over q days, corrected for autocorrelation (Lo, 2002). Autocorrelation at lag k divides the lagged sum of products by the full-sample sum of squares.
- `A_bootstrap`: 95% percentile interval for `sharpe_annual` from the stationary bootstrap (Politis and Romano, 1994), circular, mean block 20 days, 20,000 resamples, any seed. This one needs to match only to about 0.03.

## B. Many trials (`trials_*.csv`, one column per trial)

Probability of Backtest Overfitting by combinatorially symmetric cross-validation (Bailey, Borwein, Lopez de Prado and Zhu), for S = 8, 10 and 12 blocks:

- Drop rows from the start until the row count divides by S. Cut into S equal consecutive blocks.
- For every way to choose S/2 blocks as in-sample, the rest are out-of-sample.
- Score each trial by its per-day Sharpe. A trial that never moves scores 0 and stays in.
- Take the best in-sample trial (lowest column wins a tie). Find its out-of-sample rank, 1 for the worst, averaging ties, and follow the paper from the rank to the logit to the probability.
- Report `pbo`, the number of `splits`, and how many logits are negative, zero and positive.

Then, on all rows:

- `best_trial` by annual Sharpe, `best_sharpe_annual`, and `variance_of_annual_sharpes` (sample variance across all trials, including any that never move).
- `expected_max_sharpe_annual`: the expected best Sharpe among that many unskilled trials (Bailey and Lopez de Prado, 2014).
- `deflated_sharpe`: the Deflated Sharpe Ratio of the best trial, using its own length, skewness and kurtosis, and the number of columns as the number of trials.
- `n_eff_participation`: from the correlation matrix of the trials that move, the squared sum of eigenvalues over the sum of squared eigenvalues.
- `n_eff_average_correlation`: the implied number of independent trials from the average correlation, as in the appendix of the 2014 paper, over the trials that move.

## C. Deflation from summary figures (`deflation_cases.csv`)

For each case: `expected_max_sharpe_annual`, `deflated_sharpe`, and `min_track_record_days_vs_0` at 95% confidence. The number of trials may be fractional. With one trial the expected maximum is 0.

## D. Fair shares (`factorial_*.csv`)

Each row says which factors are on (1) and the resulting value. `share`: each factor's Shapley value. `total_change`: all on, minus all off. `sum_abs_interactions_of_3_or_more`: the sum of absolute Harsanyi dividends over sets of three or more factors.

## E. Exact intervals (`binomial_cases.csv`)

The exact two-sided 95% Clopper-Pearson interval for each case.

## F. Indian share-trading charges (`trades.csv`)

Each row is one order, filled in one trade, by a retail client buying or selling shares for delivery on NSE's cash market. It is the client's only trade that day. Give the charge for each line in rupees as text with two decimals, rounded the way that charge is rounded on a client's bill:

- `brokerage`: 20.00 per order, given.
- `stt`: securities transaction tax.
- `exchange`: NSE transaction charge. Where NSE charged by turnover slab, use the slab with the lowest turnover.
- `ipft`: NSE investor protection fund contribution, where billed separately.
- `sebi`: SEBI turnover fee.
- `stamp`: stamp duty. Before a uniform national rate existed, use Maharashtra.
- `indirect_tax`: service tax with its cesses, or GST, on whichever lines were taxable on that date.

No rates are given here on purpose. Find each rate, its start and end dates, what it is charged on, and its rounding rule in the act, notification or circular that set it.
