# PLAN: backtest-forensics

Gate 1 deliverable. This file fixes scope, the mutant catalogue, the cost model's sources,
the data and licensing plan, risks, and build order. No package code exists yet.
Every claim that came from research has been checked against a primary source. The results
are in section 9. Anything I could not verify is marked so and has a fallback.

---

## 1. Positioning, corrected

> Most backtesting libraries run your backtest. This one cross-examines it.

Research turned up more overlap than the charter expected (section 9.1), so the claim is
narrower and more precise than the charter's first draft:

1. **Engine-level certification.** The certifier tests the engine, not only the strategy's
   features. That includes its fill and ledger logic, a same-bar execution probe that
   perturbs only the fields of bar t that print after the fill time, and ledger invariants
   checked on every run.
2. **A mutation-tested certifier that reports its own blind spots.** Each mutant carries an
   expected verdict and an expected failing probe. The catalogue includes an equivalent
   mutant and a known-blind-spot mutant that is expected to survive, so the score is not
   inflated by construction.
3. **Attribution with interactions.** A full 2^k factorial gives every interaction term,
   plus an order-independent Shapley split that sums exactly to the total.

Prior art gets credit by name: peekahead for black-box corruption, bisection and the
detection-probability bound; qaudit for planted-defect cases with expected checks and
PSR/DSR; backtest-audit-kit for ledger invariants and mutation testing of a test suite;
freqtrade for the rerun-and-compare idea; pypbo and skfolio for PBO and CPCV. The README
says "not found" rather than "does not exist".

## 2. Architecture

Package `btforensics`, CLI `btf`. The module table from the charter stands, with these
refinements:

| Module | Refinement proposed here |
|---|---|
| `data/` | Every series carries an **availability timestamp** as well as its date. A T-bill yield is dated by auction but available from its publication time. Probes can then treat auxiliary series (risk-free, corporate actions) with the same rules as prices |
| `data/` | Raw unadjusted prices plus a corporate-action table. Back-adjustment is computed inside the pipeline, so the certifier can see it. Adjustment done by an upstream vendor is invisible to it (mutant K1) |
| `engine/` | One frozen `ExecutionConfig` dataclass holds signal time, fill rule, slippage model, cost model, sizing, stop policy and annualisation. Every catalogue defect is a named field or toggle on that config, never a code fork. This is what makes the 2^k factorial a loop over configs |
| `integrity/` | Adds a **metric recomputation probe** (M-probe). It recomputes every reported metric from the equity curve with independent code. The charter's mutant classes include "metric", and none of the charter's probes can see a metric defect |
| `integrity/` | Adds an **adverse-slippage invariant**: a buy fills at or above its reference price, a sell at or below. The range check alone cannot catch slippage with the wrong sign |
| `mutants/` | Mutants are config toggles or small patch functions applied to a copy. Each patch asserts its target occurs exactly once, so a refactor cannot silently turn a mutant into a no-op |
| `adapters/` | Firm stretch goal, after G4 only. Default conventions verified (section 9.3) |

**Pure stdlib core: yes.** I propose `engine/`, `costs/`, `integrity/` and `mutants/`
import nothing outside the standard library.

- It is auditable. A reviewer can read the whole certification path without knowing
  pandas's alignment rules. Silent index alignment is itself a common source of leaks.
- It gives bit-identity for free. The causality probes compare two runs of the same code,
  and pure Python floats with fixed evaluation order make "bit-identical" a meaningful
  assertion.
- It isolates cost. Daily bars on 10 instruments over about 15 years is roughly 40k
  bar-steps, fast enough in pure Python even for 2^6 configs times several probes.

`stats/` and `attribution/` use numpy. `data/` loaders and `report/` use pandas and
matplotlib. The boundary is enforced by a test that imports each core module with numpy
and pandas blocked.

Integrity probes, named so each mutant can declare its expected failing probe:

| Probe | What it does | Blind to |
|---|---|---|
| `P1-truncate` | Rerun on `bars[:t+1]`; decisions and fills up to t must be bit-identical | Leaks confined to bar t's own fields |
| `P2-corrupt` | Replace `bars[t+1:]` with NaN, zero, x100, shuffle, reverse; same assertion | Same as P1 |
| `P3-samebar` | Perturb only bar t's fields that print after the fill time (high, low, close, volume for an open fill); fills at t must not move | Nothing about the future; its scope is bar t |
| `P3-aux` | P3 applied to auxiliary series using their availability timestamps | Series without timestamps |
| `L1-cash` | Cash identity: cash_t = cash_0 minus buys plus sells minus all fees | |
| `L2-fees` | Recorded fees equal fees removed from cash | |
| `L3-solvency` | No negative cash unless leverage is declared | |
| `L4-range` | Fill price inside [low, high] widened by declared slippage | Fills at a legitimate but improbable price inside the range |
| `L5-position` | Position equals cumulative signed fill quantity | |
| `L6-adverse` | Slippage is never favourable | |
| `M-recompute` | Independent recomputation of return, Sharpe, drawdown and annualisation against the bar frequency | Defects in the equity curve itself |

Bisection finds the earliest divergent bar. The detection-probability bound for sampled
bars is 1 - (1 - p)^R (credited to peekahead, which ships the same bound).

## 3. Final mutant catalogue

Verdict FAIL means the certifier must flag it. PASS means it must not. The runner exits
non-zero if any actual (verdict, probe set) differs from expected.

| id | Class | Mutation | Expected verdict | Expected failing probe(s) | Why this probe and not another |
|---|---|---|---|---|---|
| T1 | temporal | Signal reads close[t+1] (shift -1) | FAIL | P1, P2 | Reads the future directly |
| T2 | temporal | Centred rolling window | FAIL | P1, P2 | Window straddles t |
| T3 | temporal | Full-sample z-score of the signal | FAIL | P1, P2 | Mean and sd use all bars |
| T4 | temporal | Decide on close[t], fill at open[t] | FAIL | P3-samebar only | **P1 and P2 pass**: nothing after t is read. This is the teaching mutant for why corruption of the future is blind to same-bar leaks |
| T5 | temporal | Back-adjustment factors use corporate actions dated after t | FAIL | P1 | Truncation removes the future action and changes past adjusted prices |
| T6 | temporal | Risk-free applied from the auction date, not the day after publication | FAIL | P3-aux | Only visible through availability timestamps |
| L1 | ledger | Fees computed and recorded but not debited | FAIL | L1-cash, L2-fees | |
| L2 | ledger | Slippage with the wrong sign on sells | FAIL | L6-adverse | L4-range usually passes, which is why L6 exists |
| L3 | ledger | Sizing ignores costs (spends all cash, then pays fees) | FAIL | L3-solvency | |
| L4 | ledger | Drawdown guard clamps equity at zero | FAIL | L1-cash | Clamped equity breaks the identity |
| L5 | ledger | Position updated by ordered quantity when the fill was partial | FAIL | L5-position | |
| X1 | execution | Stop filled at the stop price on a gap through it | FAIL | L4-range | On a gap the stop price lies outside the bar |
| X2 | execution | Buys fill at the bar's low, sells at its high | FAIL | P3-samebar | **L4-range passes**: the price is inside the bar. It fails because low and high print after the fill |
| X3 | execution | Signal on adjusted close, fills on unadjusted price | FAIL | L4-range | Fires only on bars near a split; liveness-gated so a fixture without a split reports NO-EVIDENCE, never PASS |
| M1 | metric | Annualisation factor inconsistent with bar frequency | FAIL | M-recompute | No execution probe can see it |
| M2 | metric | Sharpe on total return labelled as excess | FAIL | M-recompute | |
| E1 | equivalent | Cash update rewritten as `cash = cash - notional - fee` instead of `cash -= notional + fee` | PASS | none | May differ in the last bit. Invariants use a tolerance, causality compares a run with itself. Shows why the two checks use different equality |
| B1 | boundary control | Strategy also reads open[t] when filling at open[t] | PASS | none | Causal and legitimate. P3 must not over-flag it. Guards against a probe that is too strict |
| K1 | known blind spot | Loader returns prices already back-adjusted by the vendor | PASS (survives) | none | The leak is in the input, not the engine. Reported as a survivor with its explanation and listed under Limitations |
| C0 | control | Clean engine on GBM, regime-switch, jump fixtures | PASS | none | False-positive rate |
| C1 | control | Clean engine with stops and targets armed | PASS | none | |

Mutation score is reported two ways: detected / 16 non-equivalent defects, and the same
with K1 counted as a survivor. Both appear in the README. Trimmed from the charter's list:
nothing. Added: T5 split out from X3, L5, B1, K1.

Every probe sample is liveness-gated, as in my earlier practice. A perturbation that moves
nothing downstream is NO-EVIDENCE, never a pass.

## 4. Attribution

`attribution/` runs a full 2^k factorial over k toggles (k <= 6, so at most 64 runs).
Outputs:

- main effects and every interaction term (Yates-style contrasts)
- Shapley value per defect, computed exactly from the 2^k table
- an assertion that the Shapley values sum to reported minus audited, to within 1e-9
- a waterfall figure

Response metrics: annualised excess return (primary) and annualised Sharpe. M1 moves only
Sharpe, which the waterfall shows explicitly.

**Naive configuration for the case study (k = 6):** T3 full-sample z-score thresholds in
the RSI strategy, T5 back-adjustment from vendor-style adjusted prices, T6 risk-free on
the auction date, X1 stops filled through gaps, a cost model with brokerage only (no STT,
stamp, exchange, SEBI or GST), and M1 annualisation mismatch. These are the mistakes that
come from using free daily data naively. By design the naive configuration does not
feature same-bar execution, undebited fees or slippage booked as commission, and
the case study does not use a short moving-average crossover as its headline strategy.

## 5. Statistics

| Function | Source (verified, section 9.4) | Reference test |
|---|---|---|
| Sharpe, Lo autocorrelation adjustment | Lo (2002), FAJ 58(4):36-52 | Independent reimplementation plus a hand-computed AR(1) case |
| PSR, MinTRL | Bailey and Lopez de Prado (2012), J. Risk 15(2):3-44, SSRN 1821643 | Worked example in the paper, numbers transcribed at G3 |
| DSR | Bailey and Lopez de Prado (2014), JPM 40(5):94-107, SSRN 2460551 | Worked example in the paper |
| PBO via CSCV | Bailey, Borwein, Lopez de Prado, Zhu, J. Comp. Finance (online 2016, print 2017), SSRN 2326253 | Cross-check against pypbo on a seeded matrix; pypbo is AGPL, so it is only a test-time oracle run out of process and never vendored |
| MinBTL | Bailey, Borwein, Lopez de Prado, Zhu (2014), Notices AMS 61(5):458, SSRN 2308659 | Closed form |
| Stationary bootstrap CI | Politis and Romano (1994), JASA 89(428):1303-1313 | Coverage property test on AR(1) with known mean |
| Robust Sharpe test | Ledoit and Wolf (2008), J. Empirical Finance 15(5):850-859 | Cited in methodology; implement only if time allows |

## 6. Cost model (NSE equity delivery)

Rates live in `costs/rates.toml` with effective-from dates and a source per row. A
backtest over 2010 to 2026 must apply the schedule in force on each trade date.

| Component | Rate in force 1 Oct 2026 | Side | Primary source |
|---|---|---|---|
| STT | 0.1% | buy and sell | NSE levies page: rates w.e.f. 1 Apr 2026 unchanged at 0.100% for delivery. Levied on VWAP value, so modelled on fill notional and documented as an approximation |
| Exchange transaction charge (NSE) | Rs 307 per crore each side (Rs 306.99 charge + Rs 0.01 IPFT) from 1 Mar 2026; Rs 297 + Rs 10 IPFT from 1 Oct 2024; slab-based before that | both | NSE circulars NSE/FA/73061 (27 Feb 2026) and NSE/FA/64232 (27 Sep 2024) |
| SEBI turnover fee | Rs 10 per crore (0.0001%) | both | NSE levies page. Halved June 2020 to March 2021 for COVID relief (to confirm from SEBI's own circular at G2) |
| Stamp duty | 0.015% | buy only | NSE levies page; Indian Stamp Act as amended by Finance Act 2019, collected via clearing corporations from 1 Jul 2020. Before that it was state-wise, so pre-July-2020 trades use a documented approximation |
| GST | 18% on brokerage + exchange charges + SEBI fee | both | NSE levies page (18%); base as on broker contract notes |
| Brokerage | Configurable: zero (discount-broker delivery) or flat per order | both | Zerodha charges page, secondary, used only as a realistic default |
| DP charge | Per scrip on sell days, optional | sell | Broker-specific; off by default and documented |

Tests: at least three hand-computed contract-note examples, one per rate regime, with
every line item asserted. Plus flat-bps and tiered models for comparison.

## 7. Data and licensing

- **Universe:** Nifty 50 index level plus 8 NSE large caps (proposed: RELIANCE, HDFCBANK,
  ICICIBANK, INFY, TCS, ITC, LT, HINDUNILVR). Choosing today's large caps is survivorship
  bias, and the report says so plainly.
- **Source:** Yahoo Finance via `yfinance`, fetched locally by `scripts/fetch_data.py`
  into gitignored `data/raw/`. Yahoo's terms prohibit sharing or sublicensing API content
  without written permission. yfinance's own README says the API is "intended for personal
  use only". NSE's Data Usage and Sharing Policy requires a signed agreement to
  redistribute. **No market data is ever committed.** `data/manifest.json` records source,
  fetch date, range, row count and SHA-256 per file.
- **Raw prices:** I need unadjusted OHLC plus splits and dividends, so the pipeline owns
  adjustment. yfinance's adjustment defaults have changed across versions, so the fetch
  pins the version and requests raw prices explicitly. To confirm at G4.
- **Risk-free:** 91-day T-bill cut-off yields from RBI auction press releases, applied from
  the trading day after publication. RBI's site terms prohibit caching and framing its
  content and require permission for deep links. So the series is treated like market
  data: fetched locally, never committed, and cited by press-release number rather than
  deep link. **I did not find a verified licence-safe programmatic source.** The default
  is therefore a documented constant with a sensitivity table, and the fetched series is
  an optional local path. The report states which one produced each number.
- **CI:** synthetic fixtures only (GBM, regime-switch, jump, plus one fixture with a split
  and a dividend so T5, X3 and K1 have live evidence). All seeded.

## 8. Case study protocol

1. Commit `reports/preregistration.md` **before any real-data run**: strategies, the
   parameter grid, declared trial count N, verdict metrics and thresholds. Proposed grid:
   MA crossover fast in {5, 10, 20} x slow in {50, 100, 200} (9), 12-1 cross-sectional
   momentum with top-k in {2, 3} (2), RSI(14) mean reversion with entry thresholds
   {25, 30} x exit {50, 60} (4). N = 15 declared, with every variant tried counted.
2. Run the naive configuration and record what it reports.
3. Certify it. It must fail, through the expected probes.
4. Factorial and Shapley waterfall from naive to audited.
5. Deflate the audited result: PSR, DSR with N = 15, PBO via CSCV, bootstrap CIs, intrabar
   best/worst interval.
6. State the verdict, including "no edge after costs" if that is what comes out.

## 9. Verification of charter [verify] items (checked 1 Oct 2026)

### 9.1 Related work

| Claim | Status | Evidence and correction |
|---|---|---|
| freqtrade `lookahead-analysis` reruns with truncated data, tests strategy not engine, does not test itself | **Confirmed**, with detail | Docs: it runs a baseline backtest, then reruns each entry and exit separately and compares indicator, entry and exit columns. It does not inspect strategy code, and it verifies only signals that fired. Nothing tests the fill or ledger logic |
| peekahead (arielb57) does corruption tests on feature functions, one leak at a time | **Corrected** | Exists (MIT, pushed 17 Sep 2026). Black-box feature corruption (removal, noise, spike, dip, permutation), bisection to the earliest leaking row, per-column attribution, horizon, a detection bound 1-(1-p)^R, and pricing a leak in Sharpe. "One leak at a time" undersells it: it attributes per column and prices one feature at a time. **Our bisection and detection bound are the same ideas and must be credited** |
| qaudit (wcsmars) plants whole-scenario defects and runs PSR/DSR; its defects are not mutants of its own detector with an expected failure mechanism | **Corrected** | Repo is `wcsmars/Backtest-Validation-and-Bias-Detection`; the package is `qaudit` (MIT). Its demo runs 1 clean control and 9 planted-defect cases, and each case lists the **check IDs it is expected to trigger**, exiting non-zero on a miss. So it does assert an expected mechanism. The true difference: its defects are whole-pipeline scenarios in exported tables, not mutants of an engine, with no equivalent mutant and no survivor reporting |
| backtest-audit-kit (rytjy) lints for lookahead and checks ledger invariants | **Corrected (incomplete)** | Also ships `checks/mutants.py`, mutation testing of the user's test suite with survivors as blind spots, plus a fee checker. Its lookahead check is an AST linter. No licence file found |
| pypbo, mlfinlab (now paid), skfolio implement PBO/DSR pieces | **Partly corrected** | pypbo: PBO plus metrics, AGPL-3.0. mlfinlab: public repo is an issue tracker only, "all rights reserved" licence, purchase required: paid confirmed. **skfolio implements CombinatorialPurgedCV but I found no PBO or DSR function in its source tree**, so credit it for CPCV only |
| Nothing found does engine-level certification plus mutation-tested detector with expected mechanisms plus factorial attribution with interactions | **Confirmed as "not found"**, narrowed | The combination was not found. Each part except engine-level same-bar certification and interaction attribution has close prior art (above). Section 1 carries the narrowed wording |

### 9.2 Cost rates

| Item | Status | Evidence |
|---|---|---|
| Current Indian delivery rates | **Confirmed, with a correction to the structure** | NSE's own levies page and circulars (section 6). Correction: the exchange charge is not one number. It changed on 1 Oct 2024 (slab to uniform) and was restructured on 1 Mar 2026 (IPFT moved into the charge, total Rs 307/crore unchanged). The cost model must be dated. STT is levied on VWAP value, not fill price |

### 9.3 Adapter default fill conventions

| Library | Status | Evidence |
|---|---|---|
| backtesting.py | **Confirmed** | Docs: `trade_on_close=False` by default, so market orders placed in `next()` fill at the next bar's open. Commission defaults to 0. Same-bar stop and take-profit ordering is not documented, so it will be tested empirically if the adapter is built |
| vectorbt | **Confirmed from source** (`_settings.py`, `portfolio/enums.py`, `portfolio/nb.py`) | `from_signals` default `price=np.inf`, which means "replaced by the current close". Signals are not shifted: the docstring tells users to `fshift(1)` themselves. Fees and slippage default 0. Stops default to `stop_exit_price="stoplimit"` (fill at the stop price) and the stop-loss is checked before take-profit on the same bar. So vectorbt's defaults give same-bar close execution with no lag unless the user shifts signals, which P3 should flag. Worth reporting accurately and without spin |

### 9.4 Citations

| Citation | Status | Evidence |
|---|---|---|
| PSR and MinTRL, Bailey and Lopez de Prado (2012), SSRN 1821643 | **Confirmed** | Crossref: "The Sharpe ratio efficient frontier", J. Risk 15(2):3-44. SSRN listing matches |
| DSR, Bailey and Lopez de Prado (2014), SSRN 2460551 | **Confirmed** | Crossref: JPM 40(5):94-107 |
| PBO via CSCV, Bailey, Borwein, Lopez de Prado, Zhu (2017), SSRN 2326253 | **Confirmed, date nuance** | Crossref: J. Comp. Finance, published online Sept 2016. Cite the print year and note the online date |
| MinBTL, same authors (2014), SSRN 2308659 | **Confirmed, title added** | The paper is "Pseudo-Mathematics and Financial Charlatanism", Notices AMS 61(5):458 |
| Politis and Romano (1994) | **Confirmed** | JASA 89(428):1303-1313 |
| Lo (2002) | **Confirmed** | FAJ 58(4):36-52 |
| Ledoit and Wolf (2008) | **Confirmed** | J. Empirical Finance 15(5):850-859 |

SSRN blocked automated fetches. The SSRN IDs were matched to titles through search-engine
listings of the SSRN pages. The bibliographic details come from Crossref.

### 9.5 Data licensing

| Claim | Status | Evidence |
|---|---|---|
| Yahoo terms do not permit redistribution | **Confirmed** | Yahoo Developer API Terms prohibit selling, sharing, transferring or sublicensing API content without written permission. yfinance README: "intended for personal use only" |
| NSE terms do not permit redistribution | **Confirmed** | NSE Data Usage and Sharing Policy: redistribution requires a signed agreement with NSE or NSE Data and Analytics |
| A licence-safe T-bill fetch exists | **Could not verify** | RBI publishes results as press releases, but its site terms prohibit caching and framing. Fallback in section 7 |

## 10. Risks

| Risk | Mitigation |
|---|---|
| Positioning overclaims against prior art | Section 1 wording, a related-work table in the README, reviewed at G5 |
| Scope exceeds what the author can defend live | Adapters stay stretch. `.private/learning.md` covers every module. Anything the author cannot explain at G4 gets cut |
| Bit-identity breaks for innocent reasons (dict ordering, float summation order) | Pure stdlib core with a deterministic evaluation order. The E1 mutant documents the tolerance boundary |
| yfinance raw-price behaviour changes | Pinned version, SHA-256 manifest, and a loader test that fails if returned prices look pre-adjusted around a known split |
| T-bill data unavailable under clean terms | Constant plus a sensitivity table as the default path |
| Pre-July-2020 stamp duty and pre-Oct-2024 slab charges are approximations | Stated in the report, with sensitivity to the cost model shown |
| Provenance leak | `tests/test_provenance.py` plus a pre-commit hook from the first code commit. The forbidden list lives only in `.private/` |
| Negative result looks weak | Framed as the finding. Pre-registration makes it credible |

## 11. Sequence

| Gate | Work |
|---|---|
| G2 CORE | provenance test and pre-commit hook first; bar model and synthetic fixtures; `ExecutionConfig`; engine; costs with contract-note tests; integrity probes and invariants; mutant runner printing the table; CI matrix 3.10 to 3.12 |
| G3 ANALYTICS | factorial and Shapley with exact-sum test; stats against reference examples; bootstrap; intrabar best/worst bounds |
| G4 CASE STUDY | fetch script and manifest; commit pre-registration; naive run, certification, waterfall, deflation; generated report; `make reproduce` |
| G5 AUDIT | fresh clone, `make test`, `make reproduce`, CI green, gitleaks over history, provenance scan, README-number-to-command map |

**What I would cut if time ran short, in order:** adapters; Ledoit-Wolf test; MinBTL;
the jump fixture; tiered cost model. I would not cut the same-bar probe, the equivalent
and blind-spot mutants, the exact-sum assertion or pre-registration, because those are
the claims.
