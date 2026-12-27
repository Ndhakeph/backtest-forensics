# Methodology

A backtest simulates a trading rule on past data. Small bugs (reading future prices, omitting statutory fees, or cherry-picking from a grid) can invent profits that never existed.

This guide explains every method in `btforensics` in plain language: the question it answers, how it works step by step, what it cannot tell you, and where it lives in the code. Run numbers live in the README and reports, not here.

## 1. The one rule

**Question.** Did any decision or fill use data that did not yet exist at that moment?

**How it works.** Every datum in `Market` carries a print time, `Instant = (bar_index, minute_of_day)` in IST: daily `open` prints at `09:15` (minute 555); daily `high`, `low`, `close`, and `volume` print at `15:30` (minute 930); auxiliary series carry an explicit `known_at` instant per bar; corporate actions print at `15:30` on `announce_index`.

Every output (`Decision`, `Fill`, `LedgerRow`) is also time-stamped. Causality reduces to one rule ([plan.md](plan.md), section 12):

1. Nothing printing at or after a decision's execution time may change that decision.
2. Nothing outside a fill rule's declared inputs may change that fill.

The certifier enforces its own fixed table (`FILL_RULES`) for bar `t`, never trusting self-reports:

| Fill rule | Time | May read on bar `t` | Must not read on bar `t` |
|---|---|---|---|
| `open` | `09:15` | `open` | `high`, `low`, `close`, `volume` |
| `stop` | `09:15` | `open`, `high`, `low` | `close`, `volume` |
| `target` | `09:15` | `open`, `high`, `low` | `close`, `volume` |
| `close` | `15:30` | `close` | `high`, `low`, `volume` |

Letting `stop` and `target` (at `09:15`) read `high` and `low` is the one deliberate exemption, because daily bars cannot tell when inside the day a level was touched. They may be read to see that the level was reached, never to set the price: moving only the high of a bar must not move the price of an order that fills there either way. Every other field obeys strict print-time order: an `open` fill cannot read `high`, `low`, `close`, or `volume`, and a `close` fill must follow a decision made before `15:30` without reading `close[t]`.

**Cannot tell you.** Timing is not realism (liquidity, auctions, circuits, overfitting), nor can it see data altered before entering `Market`.

**Code.** `src/btforensics/data/market.py`, `src/btforensics/engine/record.py`, `src/btforensics/integrity/probes.py`.

## 2. The certifier

**Question.** Given only a black-box function `Market -> RunRecord`, does the backtest depend on later-printing data or break any ledger, fill, declaration, or metric rule?

**How it works.** `certify` runs the backtest twice on the unmodified `Market`. If the two runs differ, it refuses (`NotRepeatable`, exit 2), because a perturbation would then prove nothing. The first run is the baseline: `certify` runs five randomized probes against it (`r` draws each, default 32, from the first baseline fill bar `ff` onward), then one probe that visits every bar, and checks ten deterministic invariants on it. Probes encode floats via `float.hex` for bit-identity (`NaN` equals `NaN`); invariants use tolerance `1e-6 + 1e-9*max(|a|, |b|)` so benign floating-point reassociation does not false-alarm.

### Causal probes

| Probe | Comparison | Perturbation | Catches |
|---|---|---|---|
| `F-future` | Bar-indexed (`bar<=c`) | Corrupts bars `c+1..n-1` (`x100`, `shuffle`, `reverse`, `nan`, `zero`) | Future-bar signal or adjustment leaks |
| `F-truncate` | Bar-indexed (`bar<=c`) | Slices market to `0..c` and earlier-announced actions | Future reads and sample-length effects |
| `F-samebar` | Time-stamped | Valid OHLCV edits of post-execution bar-`t` fields | Same-bar decision and fill leaks |
| `F-aux` | Time-stamped | Scales aux values with `known_at>=theta` up 50% to 150%, and turns their sign in half the draws | Pre-publication rate or index reads |
| `F-actions` | Time-stamped | Drops (50%) or bumps (20% to 80%) actions with `announce_index>=a` | Pre-announcement action reads |
| `F-sweep` | Time-stamped, at every bar `t` | Two or three constructed futures per bar (below) | Leaks on any bar, however rare |

**Why `F-future` and `F-truncate` are bar-indexed on purpose.** Common open-source checkers corrupt or cut bars after `c` and compare `bar <= c`. Mirroring that rule lets our ablation measure what it misses. Because `bar <= c` excludes bar `c+1`, a decision on `c+1` reading `close[c+1]` and filling at `open[c+1]` (same-open) or `close[c+1]` (same-close) is invisible to both probes. Also, a market cut at `c` lacks bar `c+1`, so time-stamped comparison would fail clean engines on absence. For the same reason `F-truncate` tolerates two habits when the baseline shows them at its own end too: emitting no decision that would execute past the last bar, and booking no close fill at the last close.

**`F-samebar`: perturbations (a) to (d) and fill-anchored draws.** One draw applies all of them and counts as one sample, however many of them detect something. A perturbation is live when it moves something in the record; for (c), only when there is a fill of those rules to compare, since an equity mark that moves with the close is no evidence about a fill. Every draw keeps OHLCV valid (`high` stretches 1% to 10% above fixed prices, `low` 1% to 10% below, redrawn `open`/`close` lands 5% to 95% inside `[low, high]`, `volume` scales log-uniformly by 0.02x to 2.0x). For each bar `t`, drawn uniformly from the bars in `[ff, n-1]` on which a decision executes or a fill happens:

- **(a)** For each execution instant `tau` on bar `t`, take bar-`t` fields `S` printing at or after `tau` and perturb `S - {open}`. Decisions and non-reading fills up to `tau` (by `FILL_RULES`) must stay bit-identical.
- **(b)** Perturb all of `S` (including `open` at `09:15`); decisions with `exec_time <= tau` must stay bit-identical, catching decisions reading their own execution print.
- **(c) Fill-anchored draw.** Each non-open rule has a forbidden set `U_r` (`{close, volume}` for `stop`/`target`; `{high, low, volume}` for `close`), and uniform draws rarely land on a bar with a stop. So half the draws come from bars where the baseline fills under those rules. The other half come from bars where such a fill could have happened and did not, because a leak can also withhold a fill: a bar that carries a position in, for stops and targets, or the uniform bar `t`, for closes. Perturb `U_r` there and require that bar's fills of those rules to stay bit-identical, none appearing and none vanishing. If the changed high or low touched a stop earlier in the day, the close fills may change honestly, so closes are then tested again with `volume` alone. Every draw is still an iid draw from one stated mixture, so the interval below stays valid.
- **(d) Level.** On the stop-and-target bar of (c), move only the high, then only the low, each once further out and once in as far as the bar allows. An order that fills either way must fill at the same reference price, an order that fills at the open must not depend on the move, and an exit triggered by the other extreme must stay unless an order this extreme triggers took its place.

**`F-sweep`: every bar, no chance involved.** A run can only answer for the first instant at which its data differ. A backtest that peeks on one bar in 300 is therefore seen only by a run whose data first differ right there, and random draws rarely land on it. Covering every bar takes at least one run per bar; `F-sweep` makes about two:

- **`open`** replaces everything from the open of `t` on. Decisions executing up to that open, and fills and ledger rows before it, must not move.
- **`close`** keeps the open of `t` and replaces the rest. Decisions executing up to the close of `t`, and fills that may read none of the replaced fields, must not move.
- **`exit`**, only for backtests with stops, targets or close fills, and only on bars that carry a position in or have such a fill, replaces what those rules may not read.

The replacement is not random, because a decision that read the future could read a new random one and decide the same. In `open` and `exit` every later move is mirrored and made four times larger, so what went up now falls hard. In `close` every later price equals the last known one and the market ends a bar later, so nothing is left to dodge or to catch. Volume and auxiliary series are turned the same way. There is no sampling, so there is no interval: the report states how many bars were covered (`--sweep` sets a limit). It compares ledger rows only before `t`, so a value booked at a close and published later that evening (`T6`) is left to `F-aux`.

### Invariants

An invariant that only replays the record's own numbers can be satisfied by a consistent lie. So wherever the market or a public schedule holds the true figure, the check uses that instead.

- **`L1-cash`**: replays `initial_cash`, fills (notional and fees), dividends, and interest against ledger cash (within tolerance).
- **`L2-fees`**: itemised fee lines must sum to the fee charged, and no fee is negative. With a cost schedule (`btf certify --costs nse-delivery`), no fill may pay less than that schedule, less 1% and Rs 1. With neither lines nor a schedule there is nothing to compare: the item reads `N/A` and the report says fee levels were not checked.
- **`L3-solvency`**: unless `leverage_allowed` (`N/A`, and the report says so), cash stays at or above `-1e-9`, at every close and also after each execution instant inside the day, with the fills of one instant netted.
- **`L4-range`**: fill price lies in raw `[low*(1-slip), high*(1+slip)]` (within `1e-9`), and an `open` or `close` fill is referenced to that bar's own open or close. A stop or target may not fill better than the open when the open is already past it, and no fill may be larger than the bar's whole volume (skipped when the volume is 0).
- **`L5-position`**: replays signed fill quantities and splits; non-zero positions match the ledger exactly.
- **`L6-adverse`**: every fill pays at least the slippage the record declares: buys at or above `ref_price*(1+slip)`, sells at or below `ref_price*(1-slip)`.
- **`L7-income`**: recomputes dividends from the market's own actions and the shares held into the ex-date, so a doubled, invented or missing dividend fails. Interest has a ceiling: all credits of a bar together may not exceed cash times the published rate, under the most generous day count. `N/A` when there is no income to compare.
- **`L-equity`**: ledger equity equals cash plus holdings marked at raw `close[bar]` (within tolerance), and the ledger has exactly one row for every bar, from no later than the first fill to the end. Metrics computed on a ledger with holes can agree with it and still be wrong.
- **`M-recompute`**: recomputes total return, CAGR, max drawdown, annualisation (median gap: 252 daily, 52 weekly, 12 monthly), and excess-return Sharpe (published `rf`) from ledger equity. Accepts `ddof` 0 or 1 and `equity[0]` or `initial_cash` peak; skips Sharpe when excess-return sd is at or below `1e-12`. An engine with another published convention declares it in `RunRecord.conventions`: `sharpe:compounded` (geometric mean and compounded variance, as Backtesting.py does) or `cagr:calendar` (years of 365.25 calendar days). A declared convention replaces the default, so a record cannot claim whichever fits, and an unknown name fails.
- **`D-declared`**: ties the fills to the decisions. Fill `exec_time` and `inputs` match `FILL_RULES`; a fill on a bar with no ledger row fails; a `stop`/`target` that sells the position to zero needs no decision; and every other fill, including a buy stop and a partial exit, moves the position toward the latest weight decided for that symbol at or before `exec_time`, never past it (tolerance one share plus 1%). Without that link a leaking backtest could report harmless decisions beside the fills it really made, and the probes would watch the harmless ones.

### Verdicts and Clopper-Pearson intervals

Each check yields `N/A` (feature absent), `FAIL` (violation detected), `PASS` (zero violations across at least one live sample, where perturbation changed the full record or the invariant checked items), or `NO-EVIDENCE` (zero live samples; exceptions under perturbation count under `errors`, never `PASS` or `FAIL`). The certificate is `FAIL` if any item fails, `PASS` if all non-`N/A` items pass, else `NO-EVIDENCE`.

For each probe with `live > 0`, `clopper_pearson` computes the exact two-sided 95% binomial interval on per-draw detection rate `p` via log-space tail bisection (Clopper and Pearson 1934). Zero hits in `live` draws still leaves a positive upper bound on `p`, because a rare leak can escape every draw. For separate iid uniform draws, `detection_bound(p_lower, r) = 1 - (1 - p_lower)^r` lower-bounds detection in `r` draws. Thus `PASS` means "no evidence of a leak at this power", not a proof. The report turns this into a table: the chance that a leak on 1%, 5% or 10% of bars escapes all `r` draws, `(1 - share)^r`. At `r = 32` a leak on 1 bar in 100 escapes one sampled probe 72% of the time. `F-sweep` closes that gap for every bar it covers.

**Severity and exit codes.** Exit 0 means nothing at or above `--fail-on` was found. Exit 1 means something was; the default threshold is `major`, so every `FAIL` verdict exits 1. Exit 2 means no verdict was reached: the target could not be loaded, raised, returned something other than a `RunRecord`, or was not repeatable.

**Cannot tell you.** Cannot prove causality (undecidable in general), perturb state outside `Market`, catch upstream vendor adjustment, or measure edge.

**Code.** `src/btforensics/integrity/certify.py`, `src/btforensics/integrity/probes.py`, `src/btforensics/integrity/invariants.py`, `src/btforensics/integrity/stats.py`, `src/btforensics/report.py`.

## 3. Testing the tester

**Question.** Does the certifier catch target bugs via the right probes, avoid false alarms on clean engines, and expose its blind spots?

**How it works.** Using mutation testing (DeMillo, Lipton, and Sayward 1978) and metamorphic testing (Chen, Cheung, and Yiu 1998), `CATALOGUE` pairs seeded synthetic markets with backtests (mostly single field flips on `ExecutionConfig`). Each row declares both an **expected verdict** and an **exact expected failing probe set**. A `FAIL` row matches only if `actual == "FAIL"` and `failing == expected_probes`; `btf mutants` exits non-zero on any mismatch.

| Class | Rows | Role |
|---|---|---|
| `temporal` | T1-T6, X4, R3, R5, R6, R10, R17 | Signal, timing, adjustment, and rate look-ahead |
| `ledger` | L1-L5, R4, R7, R9, R12-R15 | Fees, slippage sign, solvency, cash clamp, position/mark, dividends, missing rows, interest, intraday overdraft |
| `execution` | X1-X3, X5, R1, R2, R8, R11, R16, R18 | Gap stops, bar-best/adjusted fills, volume caps, close-confirmed stops, unpaid slippage, stops and targets that follow the bar's high, oversize orders |
| `metric` | M1, M2 | 365-day annualisation, total-return Sharpe labelled excess |
| `equivalent` | E1 | Sequential cash update (`cash-notional-fee`): causal, last-bit shift, `PASS` |
| `boundary` | B1 | Decide close `t`, fill close `t+1`: causal, `PASS` |
| `control` | C0a, C0b, C1-C11 | Clean engine (regimes, stops, actions, rates, `ddof=1`, `initial_cash` peak, fee schedule, positions held through a split and a dividend, no decision past the last bar, close fills with stops, a trailing stop on earlier highs, an auxiliary series read after publication): `PASS` |
| `blind-spot` | T7, T8, T9, K1 | Real leaks surviving (`PASS`) by design |

**Controls and equivalent mutant.** Any `FAIL` on `B1`, `C0a` to `C11`, or `E1` is a false alarm. `E1` tests both equality rules: invariants accept its last-bit shift by tolerance; probes compare `E1` only with itself.

**Survivors by design (`T7`, `T8`, `T9`, `K1`).** **T7 (`CapturedFrame`)** reads a frame captured at construction instead of `Market`, beyond black-box perturbation. **T8 (withheld close order)** declares a standing order and waits for an up close to fill it; a close fill may read the close, so its timing cannot be told apart from a cash or volume limit. **T9 (dropped order)** declares a weight in a symbol and never trades it, for the same reason. **K1 (`vendor_adjusted`)** arrives pre-adjusted with actions stripped; nothing inside the engine leaks, so only `check_raw` (Section 7) catches it.

**Rows that got past the certifier first (`R1` to `R18`).** Each of these passed an earlier version, was reproduced as a failing test, and only then was fixed (`reviewer_found=True`). They are caught now because the certifier was changed to catch them, so they are regressions, not evidence of detection. An independent model reviewing the code on 18 Dec 2026 found six: **R1** (close fills capped by `volume[t]`, `F-samebar`), **R2** (stop confirmed by `close[t] < stop`, fill-anchored `F-samebar`), **R3** (same-close fill without decisions, `D-declared`), **R4** (positions marked at `high[t]`, `L-equity`), **R5** (same-open leak only on first fill bar `ff`, caught once sampling includes `ff`, `F-samebar`), and **R6** (same-close fill behind constant declared decisions, `D-declared`). A blind test on 24 Dec 2026 found three: **R7** (dividends doubled, `L7-income`), **R8** (slippage declared but not paid, `L6-adverse`), and **R9** (no fees, `L2-fees` with a schedule). A second model review the same day found six: **R10** (a filter fitted on a burn-in period it also trades, whose leak ends before the first fill, `F-sweep`), **R11** (trailing stop lifted by the same bar's high, `F-samebar`), **R12** and **R13** (ledger kept on some bars only, `L-equity`), **R14** (interest once per symbol, `L7-income`) and **R15** (cash overdrawn between open and close, `L3-solvency`). A second blind test found three: **R16** (target filled at the high, `F-samebar`), **R17** (published data read early for its sign, `F-aux`) and **R18** (orders larger than the bar's volume, `L4-range`).

**Outside the catalogue.** Sets that are not catalogue rows:

- `reports/blind-test/`: 22 backtests written and hashed by a separate session before any was scored. Spent.
- `reports/blind-test-2/`: 46 more, on an engine of their own, written and scored the same way. Spent. The first scores of these two sets are the only blind detection figures in the project.
- `reports/real-engine/`: honest runs of Backtesting.py, an engine nobody here wrote.
- `reports/recalculation/`: the statistics and charges (not the checks), worked out by another AI from a written specification. All 757 values it gave match; 346 charges were left blank.
- `scripts/stress.py` (output in `reports/stress.md`): honest backtests across strategies, fixtures, fill timings and cost models, including a second engine that shares no code with the reference one, plus broken ones the catalogue does not hold. The author of the checks wrote it, so it guards against false alarms and regressions; it is not blind.

**Census, not a sample.** The catalogue is a hand-built roster, not a random sample of bugs, so its total carries no confidence interval.

**Ablation table.** `runner.summary` groups checks into **future-only** (`F-future`, `F-truncate`), **fill-time** (`F-samebar`, `F-aux`, `F-actions`, `F-sweep`), and **invariants** (all ten checks), reporting **catches**, **unique catches**, and **still caught without it**. Shared catches (like `X2`: `F-samebar` and `L6-adverse`) count in `catches` for both and `unique` for neither.

**Cannot tell you.** Cannot guarantee catching an unimagined leak class or measure bug frequency in practice.

**Code.** `scripts/stress.py`, `reports/blind-test/`, `src/btforensics/mutants/catalogue.py`, `src/btforensics/mutants/runner.py`, `src/btforensics/engine/fixtures.py`, `src/btforensics/engine/config.py`.

## 4. Attribution

**Question.** When several defects separate a naive backtest from an audited one, how much of the gap belongs to each defect, and how do they interact?

**How it works.** Flipping defects one at a time depends on order whenever defects interact (e.g., costs bite harder when another bug adds trades).

1. **Full `2^k` factorial (`run_factorial`).** Evaluates all `2^k` subsets of up to `k=6` toggles (`Factor`, at most 64 runs) in bitmask order from audited (`empty`) to naive (`all`). Non-finite cells store `None`, causing attribution to raise.
2. **Shapley values two ways (`attribute`).** Splits `v(all)-v(none)` via two independent algorithms that must agree per factor within `1e-9` (relative, for values above 1):
   - *Permutations* (`shapley_by_permutation`, Shapley 1953): averages marginal jumps `v(S U {i})-v(S)` over all `k!` orders.
   - *Harsanyi dividends* (`shapley_by_dividends`, Harsanyi 1963): computes coalition synergy `d(S) = sum_{T<=S} (-1)^(|S|-|T|)*v(T)` (Moebius inversion) and splits equally: `phi_i = sum_{i in S} d(S)/|S|`.
3. **Identity vs cross-check.** Every permutation telescopes from `v(none)` to `v(all)`, so `sum(phi) = v(all)-v(none)` is an algebraic identity for any table, not evidence. Agreement between permutations and dividends to `1e-9` is the real cross-check.
4. **Interactions and null factors.** `d({i})` are main effects; `d({i,j}) = v({i,j})-v({i})-v({j})+v(none)` are pairwise interactions; `higher_order_mass = sum(|d(S)| for |S|>=3)`. If factor `i` changes no coalition, the null-player property sets `phi_i=0`. Pre-registered inactive defects (`T3`, `T5`, `T6`) stay in the table and report zero.
5. **Primary vs secondary response.** Primary is the backtest's reported Sharpe (`rec.metrics.sharpe`, excess return per unit volatility), explaining its headline: `M1` (365-day annualisation) moves the headline without changing a rupee. Secondary is ledger annualised log return (`ln(E_last/initial_cash)*252/n`, `ann_log_return`), measuring actual money and giving `M1` zero share.

**Cannot tell you.** Shapley values allocate one historical gap over a declared toggle set; they are not real-world causal effects and carry no time-series (HAC) intervals.

**Code.** `src/btforensics/attribution/factorial.py`, `src/btforensics/attribution/shapley.py`, `src/btforensics/casestudy.py`.

## 5. Statistics

**Question.** After auditing, is the Sharpe ratio plausibly skill, or consistent with noise, fat tails, autocorrelation, or searching a grid?

**Conventions.** Deflation uses: (1) sample standard deviation (`ddof=1`) on daily excess returns (`sharpe()`); (2) raw kurtosis (`3` for normal) and sample skewness; and (3) annualised inputs (`sr_annual`, `var_sr_annual`, `periods_per_year=252.0`) to `dsr()`, which computes the annualised benchmark and de-annualises both by `sqrt(periods_per_year)` before calling `psr()` in per-period units.

- **PSR (`psr`, Bailey and Lopez de Prado 2012).** Probability that true per-period Sharpe exceeds `sr_star` (e.g. `0`): normal CDF of `(sr-sr_star)*sqrt(n-1) / sqrt(1 - skew*sr + ((kurt-1)/4)*sr^2)`. Negative skew and fat tails lower PSR. Ignores multiple testing and autocorrelation.
- **MinTRL (`min_trl`, Bailey and Lopez de Prado 2012).** Observations needed for `1-alpha` confidence (default `0.05`) that true Sharpe beats `sr_star`: `1 + (1 - skew*sr + ((kurt-1)/4)*sr^2)*(z_{1-alpha}/(sr-sr_star))^2` (undefined for `sr <= sr_star`). Assumes stationary iid returns and one trial.
- **DSR and `N_eff` sensitivity (`dsr`, `dsr_sensitivity`, Bailey and Lopez de Prado 2014).** Probability that the winner of `N` trials beats the expected maximum of `N` zero-skill trials, `sr0 = sqrt(V)*((1-gamma)*Phi^-1(1-1/N) + gamma*Phi^-1(1-1/(N*e)))` (`gamma` Euler-Mascheroni, `V` sample variance of annualised trial Sharpes, `sr0=0` at `N=1`), via `psr` after de-annualising. Reports declared `N` (`15` in `reports/preregistration.md`) plus two effective counts from the active correlation matrix: **participation ratio** `(sum(lambda_i))^2/sum(lambda_i^2)` (`n_eff_participation`) and **implied independent trials** `rho_bar + (1 - rho_bar) * N` clipped to `[1, N]` (`n_eff_equicorrelation`, the paper's Appendix A.3, Eq. 9: it slides from `N` when the trials are uncorrelated to `1` when they are identical), crossed with `V x {0.5, 1.0, 2.0}`. Fails if unrecorded trials were discarded.
- **PBO by CSCV (`pbo_cscv`, Bailey, Borwein, Lopez de Prado, and Zhu 2017).** Trims the `T x N` excess-return matrix from the start so even `S` divides `T` (`S=10` primary; `{8, 12, 16}` sensitivity), forms `S` contiguous blocks, and evaluates all `C(S, S/2)` half/half splits using per-period sample Sharpes (`ddof=1`). Picks in-sample winner `n*` (lowest index breaks ties), computes out-of-sample relative rank `omega = rank_oos(n*)/(N+1)` (average ties) and logit `lambda = ln(omega/(1-omega))`, and returns the fraction with `lambda <= 0`. *Ties:* a winner that lands exactly on the out-of-sample median has `lambda = 0` and counts as overfit, as the paper defines it. With an odd `N` that happens often: pure noise gives `(N+1)/(2N)`, 0.533 at `N=15`, not 0.5. The convention errs against the backtest, so the pre-registered threshold keeps it; `PBOResult.pbo_ties_split` counts each tie as one half. *Noise floor and zero-variance rule:* columns with split sd at or below `1e-12*max(1, max|x|)` (matching `sharpe()`) get Sharpe `0.0`; no-trade variants remain as trials with Sharpe `0`. Disrupts long-range dependence at block cuts and measures rank stability, not absolute edge.
- **Stationary bootstrap (`stationary_bootstrap_ci`, Politis and Romano 1994).** 95% Sharpe CI under serial dependence: draws `B=2000` length-`T` resamples from circularly wrapped geometric-length blocks (`mean_block=20`), computes annualised Sharpe (zero-variance resamples map to `0.0`), and takes `alpha/2` and `1-alpha/2` quantiles. Sensitive to `mean_block` and heavy tails.
- **Lo's eta (`lo_eta`, `lo_adjusted_sharpe`, Lo 2002).** From autocorrelations `rho_1..rho_{q-1}` (`q=252`), computes `eta(q) = q / sqrt(q + 2*sum_{k=1}^{q-1} (q-k)*rho_k)`. Zero autocorrelation gives `sqrt(q)`; positive autocorrelation lowers `eta(q)` and `eta(q)*SR_daily`. Estimating 251 lags is noisy (diagnostic only).

**Code.** `src/btforensics/stats/sharpe.py`, `src/btforensics/stats/pbo.py`, `src/btforensics/stats/bootstrap.py`, `src/btforensics/casestudy.py`.

## 6. What daily data cannot tell you: the intrabar interval

**Question.** When stop-loss and target both lie inside one daily bar, how wide is the gap between pessimistic and optimistic intraday order?

**How it works.** For a position entered before bar `t`: gap exits check `open[t]` first (both resolutions exit at `open[t]`, so gaps add no ambiguity). When `open[t]` lies strictly between stop and target while `low[t] <= stop` and `high[t] >= target`, daily bars cannot tell which hit first. `intrabar.interval` runs the engine twice (`intrabar="stop_first"` vs `"target_first"`), reporting `(min, max)` per metric and `ambiguous_bars`. One position per symbol, gap-aware exits, and no same-bar re-entry make these two runs exact bounds.

**Cannot tell you.** Which path occurred, or anything about auctions, circuits, queue priority, partial fills, latency, or T+1 settlement.

**Code.** `src/btforensics/intrabar.py`, `src/btforensics/engine/run.py`, `src/btforensics/report.py`.

## 7. Data

**Question.** How do we feed reproducible raw Indian equity prices without committing licensed data or letting vendor adjustment hide look-ahead?

**How it works.**

1. **Yahoo's "unadjusted" prices are split-adjusted.** With `yfinance` (pinned to `1.7.0`) and `auto_adjust=False`, Yahoo still divides OHLC by future splits (multiplying volume) and split-adjusts dividends, leaving only dividends in `Adj Close`.
2. **Rebuilding raw prices (`reconstruct_raw`, `raw_dividend`).** `scripts/fetch_data.py` multiplies each bar's OHLC by `split_factor_after` (product of later split ratios), divides volume by it, and multiplies dividends by it to recover Rs per share held. The engine then owns adjustment (`forward_causal` vs `full_sample_back`), keeping it visible to probes.
3. **Scaled split-jump check (`check_raw`).** Every split (`ex_index >= 1`) must satisfy `|log(close[ex-1]/open[ex]) - log(ratio)| <= 0.5*|log(ratio)|`. Scaling to `|log(ratio)|` handles small (3:2) and large (1:10) splits alike; vendor-adjusted series stay near `1.0` and raise `DataError`, catching mutant `K1`.
4. **Calendar from traded symbols only.** `load()` intersects dates across traded CSVs. The index (`^NSEI`) is an untraded auxiliary series (`index_close`); missing index days never drop trading days and carry forward the prior print with its true `known_at` instant.
5. **SHA-256 manifest, nothing committed.** `scripts/fetch_data.py` writes CSVs to gitignored `data/raw/` and records source, fetch date, `yfinance` version, range, row counts, and a SHA-256 per file in `data/manifest.json`. `load()` verifies every hash first. Because Yahoo, `yfinance`, and NSE forbid redistribution, no CSV is committed; CI runs on synthetic fixtures.

**Cannot tell you.** Cannot remove survivorship bias (today's large caps chosen with hindsight), restore delisted stocks, or supply a licence-safe RBI T-bill series (the case study uses a constant rate plus sensitivity).

**Code.** `scripts/fetch_data.py`, `src/btforensics/data/loader.py`, `src/btforensics/engine/adjust.py`, `src/btforensics/data/synthetic.py`.

## 8. Costs

**Question.** What would each NSE equity delivery trade have cost in brokerage and statutory charges on its exact date?

**How it works.** `RATE_SCHEDULE` holds dated `RateRow` entries from 2010-01-01 onward with no gaps or overlaps. Every row carries a `source_id` citing its primary Finance Act, SEBI notification, or NSE/NCL circular.

| Component | Dated schedule (2010 to 2026) | Rounding |
|---|---|---|
| STT (`stt_delivery`) | 0.125% both sides to 30 Jun 2012; 0.1% from 1 Jul 2012 | Nearest rupee, half-up |
| Exchange (`nse_txn`) | Top slab before 1 Oct 2024 (Rs 325, 345, 325, 322/crore); Rs 297 from Oct 2024; Rs 306.99/crore from Mar 2026 | Paisa (`Rs 0.01`), half-up |
| IPFT (`nse_ipft`) | Rs 0.01/crore to Mar 2023; Rs 10 to Feb 2026; Rs 0.01/crore from Mar 2026 | Paisa (`Rs 0.01`), half-up |
| SEBI fee (`sebi_turnover_fee`) | Rs 10, 20 (May 2014), 15 (Apr 2017), 10 (Apr 2019), 5 (Jun 2020 to Mar 2021), Rs 10/crore from Apr 2021 | Paisa (`Rs 0.01`), half-up |
| Stamp duty (`stamp_duty_delivery`) | 0.01% both sides to 30 Jun 2020 (Maharashtra proxy); 0.015% buy only from 1 Jul 2020 | Ceiling to whole rupee before Jul 2020; nearest rupee, half-up from Jul 2020 |
| Indirect tax (`indirect_tax`) | Service tax 10.3% to 15.0% before Jul 2017 (brokerage+exchange); GST 18% from Jul 2017 (+IPFT), +SEBI from 18 Jul 2022 | Paisa (`Rs 0.01`), half-up on rounded base sum |

`IndiaDelivery.fees` converts notional to `Decimal` at four decimal places, so that float noise cannot push a charge over a rounding step, rounds each statutory line separately by its row's mode, and taxes the sum of rounded base lines. The rupee rounding of STT and stamp duty comes from the law. The paisa rounding of every other line is this project's convention: no circular found states a rule. Pre-July-2020 stamp duty rounds **up** (`ROUND_CEILING`, matching the Maharashtra Stamp Act: "One rupee for every rupees 10,000 or part thereof"), while post-July-2020 stamp duty and STT round half-up to the nearest rupee. `BrokerageOnly` and `FlatBps` share `CostModel` for baselines and sensitivity.

**Known gaps in the schedule.**

- **Smaller stocks, 1 Aug 2020 to 31 Mar 2023.** NSE then charged Rs 275 per crore a side on EQ-series stocks outside the NIFTY 50 and NIFTY Next 50 (debt ETFs and stocks under GSM surveillance excepted), under NSE/FA/46225, 47844, 49796, 50832, 51855 and 53913. The schedule keeps the standard Rs 325 and then Rs 345, so it overcharges those stocks by up to 70 paise per lakh, plus GST. This stays inside the tolerance of `L2-fees`, so it cannot cause a false alarm.
- **Service tax before July 2017** is charged here on brokerage and the exchange charge, not on the SEBI fee. That is a convention: a CBEC letter (F.No. 187/107/2010-CX.4) taxes both, and several tribunal orders tax neither. Against the letter the difference is at most 3 paise per lakh.
- **IPFT before 2023.** NSE/FA/56129 calls the rate of Rs 0.01 per crore "existing" in March 2023. No source was found for its start date. It rounds to zero on ordinary orders.

**Cannot tell you.** STT legally uses daily VWAP rather than fill price; pre-July-2020 stamp duty varied by state; pre-October-2024 exchange charges were slabbed; sell-day DP charges are omitted; market impact beyond fixed slippage is not modelled.

**Code.** `src/btforensics/costs/schedule.py`, `src/btforensics/costs/models.py`.

## 9. References

- Bailey, D. H., and Lopez de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. *Journal of Risk*, 15(2), 3-44.
- Bailey, D. H., and Lopez de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality. *Journal of Portfolio Management*, 40(5), 94-107.
- Bailey, D. H., Borwein, J., Lopez de Prado, M., and Zhu, Q. J. (2017; published online 2016). The Probability of Backtest Overfitting. *Journal of Computational Finance*, 20(4), 39-69.
- Lo, A. W. (2002). The Statistics of Sharpe Ratios. *Financial Analysts Journal*, 58(4), 36-52.
- Politis, D. N., and Romano, J. P. (1994). The Stationary Bootstrap. *Journal of the American Statistical Association*, 89(428), 1303-1313.
- Clopper, C. J., and Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, 26(4), 404-413.
- Shapley, L. S. (1953). A Value for n-Person Games. In *Contributions to the Theory of Games II*, Annals of Mathematics Studies 28, pp. 307-317.
- Harsanyi, J. C. (1963). A Simplified Bargaining Model for the n-Person Cooperative Game. *International Economic Review*, 4(2), 194-220.
- Moehle, N., Boyd, S., and Ang, A. (2021). Shapley attribution of investment process features (arXiv:2102.05799; the closest prior use of exact Shapley attribution over investment-process features).
- DeMillo, R. A., Lipton, R. J., and Sayward, F. G. (1978). Hints on Test Data Selection: Help for the Practicing Programmer. *Computer*, 11(4), 34-41. (Mutation testing.)
- Chen, T. Y., Cheung, S. C., and Yiu, S. M. (1998). Metamorphic Testing: A New Approach for Generating Next Test Cases. Technical Report HKUST-CS98-01, Hong Kong University of Science and Technology. (Metamorphic testing.)
