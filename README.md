# backtest-forensics

**Most backtesting libraries run your backtest. This one cross-examines it.**

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Core: stdlib only](https://img.shields.io/badge/core-stdlib%20only-informational)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Why a naive backtest reported Sharpe 1.01 when the audited one earns 0.50](reports/case-study/waterfall.svg)

*A naive RSI backtest on eight NSE large caps (2010 to 2025) reports a Sharpe of 1.01.
The audited version of the same strategy earns 0.50. The chart splits the gap across six
defects by exact Shapley values. The certifier flags the split-adjustment leak (T5) as a
real look-ahead, yet the leak is worth exactly 0.000 here; the money is lost to fees
(COSTS) and the headline to a 365-day year (M1). Detection and magnitude are different
questions, and this project answers both.*

## The 30-second result

| Question | Answer | Command |
|---|---|---|
| Does the certifier catch planted defects? | 23 of 23, each through the probe it was expected to fail | `btf mutants` |
| ...including defects it was not built around? | 5 of 5 found by an independent reviewer, added as R1 to R5 | `btf mutants` |
| Does it cry wolf? | 0 false alarms on 9 controls and equivalents | `btf mutants` |
| How much does the common open-source check catch? | 4 of 23 (bar-indexed future corruption), nothing on its own | `btf mutants` |
| Did the case study's best strategy have an edge? | No evidence after costs: DSR 0.65 at 15 declared trials | `btf casestudy` |

All rows hold on seeds 0 to 14 at 32 samples per probe.

Why this matters in India now: SEBI's retail algo-trading framework
(SEBI/HO/MIRSD/MIRSD-PoD/P/CIR/2025/0000013, applicable to all brokers from 1 Apr 2026)
requires exchange approval per algo and a research report from registered providers, and
SEBI's Past Risk and Return Verification Agency (live since May 2026) verifies live track
records only. Backtests sit outside both. This tool satisfies no regulation and claims
none; it makes a backtest's claims checkable.

## The one rule

Every price and every event carries the time it printed: the open at 09:15, the high,
low, close and volume at 15:30, a dividend when it is announced. The certifier enforces
one rule against any backtest you hand it:

> Nothing that prints at or after a decision's execution time may change that decision.
> Nothing outside a fill rule's declared inputs may change the fill.

| Fill rule | Executes | May read on its bar | Must not read |
|---|---|---|---|
| open | 09:15 | open | high, low, close, volume |
| stop, target | 09:15 | open, high, low | close, volume |
| close | 15:30 | close | high, low, volume |

It checks the rule by perturbing exactly the forbidden fields and demanding bit-identical
decisions and fills. The usual open-source check corrupts whole bars after a cut and
compares by bar index, so a strategy that decides on today's close and fills at today's
open is invisible to it. Here is that case in two commands:

```bash
uv run btf certify btforensics.examples:reference      --market fixture_gbm --out out/clean   # PASS, exit 0
uv run btf certify btforensics.examples:same_open_leak --market fixture_gbm --out out/leak    # FAIL, exit 1
```

The leak passes F-future (the common check) and fails F-samebar (the fill-time rule).

## What it does

```mermaid
flowchart LR
    D["Raw prices, actions, rates<br/>each with a print time"] --> B["Your backtest<br/>Market to RunRecord"]
    B --> C["Certifier: 5 probes,<br/>8 ledger and metric invariants"]
    K["Mutant catalogue<br/>23 defects, 9 controls"] --> C
    B --> F["Full factorial<br/>Shapley, two ways"]
    B --> S["PSR, DSR, PBO,<br/>bootstrap"]
    C --> R["btf certify report"]
    F --> W["Waterfall"]
    S --> V["Verdict"]
```

1. **Is it causal?** Perturb what printed later; past decisions and fills must not move.
   Check the ledger: cash conserved, equity equal to cash plus positions at the close,
   fills inside the bar, costs debited, metrics recomputed independently.
2. **Does the certifier work?** A mutant catalogue: every planted defect states the
   verdict and the probe it must fail through, alongside clean controls, an equivalent
   mutant and two blind spots it is expected to miss.
3. **How much did each flaw inflate the result?** A full 2^k factorial over the defects,
   every interaction term, and Shapley values computed by permutations and by Harsanyi
   dividends that agree to 1e-9.
4. **What survives honest statistics?** PSR and MinTRL, the Deflated Sharpe Ratio at a
   pre-declared trial count, PBO by combinatorially symmetric cross-validation, and a
   stationary bootstrap.
5. **What can daily data not tell you?** When a bar touches both a stop and a target,
   both orders are run and the result is reported as an interval.

`btf certify` writes a model-validation-style report for any `module:function`: an
opinion, what was and was not testable, severity-graded findings, detection power with
exact Clopper-Pearson intervals, a ledger reconciliation, and a reproducibility stamp.

## Quickstart (synthetic data, no network)

```bash
git clone https://github.com/Ndhakeph/backtest-forensics && cd backtest-forensics && uv sync
uv run btf certify btforensics.examples:same_open_leak --market fixture_gbm --out out/leak
uv run btf mutants --r 32 --seed 0
```

## Case study: eight NSE large caps, 2010 to 2025

I committed the [pre-registration](reports/preregistration.md) before computing any
number on real data: the universe, a grid of 15 variants (MA crossover, 12-1 momentum,
RSI reversion), the selection rule, the thresholds and the defects of the "naive"
configuration. The full report is [reports/case-study/report.md](reports/case-study/report.md).

| | Naive | Audited |
|---|---:|---:|
| Selected variant | RSI(14) 30/60 | same |
| Sharpe, as the backtest reports it | 1.01 | 0.50 |
| Annualised log return | 0.180 | 0.140 |
| Certificate | FAIL: F-future, L4-range, M-recompute | |

- **Attribution of the 0.51 Sharpe gap:** M1 (a 365-day year) +0.26, COSTS (brokerage
  only, no statutory charges) +0.18, X1 (gapped stops filled at the stop) +0.07.
  T3, T5 and T6 are exactly 0. In money terms (log return) M1 is 0 too: it inflates the
  headline and earns nothing.
- **T5 is the interesting one.** Switching it off alone makes F-future pass (13 of 32
  samples detect it; 0 of 32 without it). It is a genuine look-ahead, since the dividend
  back-adjustment uses later closes, and it costs these strategies nothing, because every
  signal here ignores a uniform price scale.
- **Verdict: no evidence of edge after costs.** DSR 0.65 against a 0.95 threshold at the
  15 declared trials; it stays below 0.95 under every sensitivity (effective trial counts
  of 2.3 and 6.9, trial-Sharpe variance halved or doubled). PBO is low (0.05), so the
  in-sample ranking did hold up out of sample; the winner just is not strong enough to
  survive the multiple-testing correction. PSR(0) 0.98, MinTRL 10.7 years.
- **Survivorship:** these are today's large caps, chosen with hindsight. Every return
  above is biased upward.

## How the certifier is itself tested

Every row is a small change to the reference engine (usually one config field, sometimes
a wrapper or a tiny strategy), with the verdict and the failing probes it must produce. All 34 rows match on seeds 0 to 14.

| Family | Probes | Catches | Only it catches | Still caught without it |
|---|---|---|---|---|
| Future-only (the common check) | F-future, F-truncate | 4/23 | 0 | 23/23 |
| Fill-time rule | F-samebar, F-aux, F-actions | 12/23 | 6 | 17/23 |
| Ledger and metric invariants | 8 invariants | 13/23 | 11 | 12/23 |

- **Caught only by the fill-time rule:** T4 (same-open fill), X4 (same-close fill), X5
  (volume cap from the same bar), R1 (close fill sized by same-bar volume), R2 (a stop
  that peeks at the close), R5 (a leak on the first trading bar).
- **Caught only by invariants:** L1 to L5 (ledger bugs), X1 and X3 (fills outside the
  bar), M1 and M2 (metric bugs), R3 (a record that hides its decisions), R4 (equity
  marked at the high).
- **Survivors by design:** T7 reads data captured outside the Market it is given, which
  the `Market -> RunRecord` contract exists to forbid; K1 is vendor-adjusted input, which
  only the loader's split-jump check catches.
- **Reviewer-found rows (R1 to R5).** An independent model reviewed the code and wrote
  constructions it expected to slip through. Each was reproduced as a failing test before
  any fix; the certifier now catches all five. The catalogue total is a census of
  hand-built rows, so it carries no confidence interval; the per-probe detection rates,
  which are over random draws, do.

## Related work, and exactly how this differs

The space filled up quickly in late 2026. Credit, by name:

| Work | What it already does | What this adds |
|---|---|---|
| [freqtrade lookahead-analysis](https://www.freqtrade.io/en/stable/lookahead-analysis/) | Re-runs a strategy on truncated data and compares signals | Engine-level fills and ledger, field by field |
| [manifoldbt](https://github.com/manifoldbt/manifoldbt) | Corrupts every bar after K; bit-identical equity before K | Cut by field print time within a bar; mutation-tested probe set |
| Metrand ("Backtest audit", Oct 2026), [Rearview](https://rearview.page/docs/verification) | Cut and perturbation replays, planted engine mistakes, a second engine | Per-fill-rule forbidden fields; a published detection matrix |
| Fonseca, [arXiv 2607.04958](https://arxiv.org/abs/2607.04958) | Look-ahead freedom as temporal non-interference; shows two-run detectors miss many leaks | An empirical, field-granular test that publishes what it misses |
| AITT (Zenodo 10.5281/zenodo.22049284) | Perturbs the same-day close on toy position functions | Applied to a full engine, every post-fill field, close fills |
| [backtest-bias-suite](https://github.com/Yuming-Yang/backtest-bias-suite) | Reference engine with 8 one-bug mutants | Equivalent and blind-spot rows, reviewer-found rows, measured per-probe power |
| peekahead, qaudit, backtest-audit-kit | Feature-level corruption; planted scenarios with PSR/DSR; ledger lint | Engine-level certification with expected failure mechanisms |
| Moehle, Boyd and Ang, [arXiv 2102.05799](https://arxiv.org/abs/2102.05799) | Exact Shapley attribution over on/off investment-process features | Applied to backtest defects, with a Harsanyi cross-check |
| skfolio, pypbo | PSR, DSR, PBO | Used, not claimed |

The narrowed claim: a field-granular, fill-time-keyed certifier for a full engine; a
probe set whose detection power is measured against a catalogue that includes
equivalent, blind-spot and independently found defects; and attribution with
interactions. Each is "not found in my search", never "does not exist".

## Limitations

- A PASS means no leak was found at the measured power, not that none exists. A leak on
  one bar of thousands is found only as often as that bar is drawn; the report's
  per-probe intervals say how strong the evidence is.
- The certifier sees only what reaches it through `Market`. Data captured elsewhere (T7)
  or adjusted before loading (K1) is outside its reach.
- Fee totals are not reconciled line by line against the cost schedule.
- Daily bars only: no auctions, circuit limits, queue position, partial fills or T+1
  settlement mechanics.
- The case study uses a hindsight universe (survivorship) and a constant 6.5% risk-free
  rate (5% and 8% as sensitivity), not the T-bill series.
- The mutant catalogue is hand-built plus five independently found rows; it is evidence
  about these defects, not about defects in general.

## Reproduce everything

```bash
make check        # ruff, mypy --strict, 536 tests (98% coverage), provenance scan
make reproduce    # refetch, verify SHA-256 against data/manifest.json, mutants, case study
```

Market data is never committed; `data/manifest.json` pins every file by SHA-256, and
`make reproduce` stops if Yahoo has revised any of them (a refetch on 18 Dec 2026 matched
all 10 files). The method behind every number is in
[docs/methodology.md](docs/methodology.md), written for a reader who is not a quant.

## What I learned

- Detection and magnitude are different questions. The split-adjustment leak is real
  and worth nothing here; the defects that moved the number were a fee model and a
  calendar.
- The reference engine is easier to write than the checker that keeps it honest. An
  outside reviewer found five ways past my first certifier, and turning each into a
  catalogue row taught me more than the 18 I had designed.
- Vendor data needs its own checks: Yahoo's "unadjusted" prices are split-adjusted, and
  its index series silently misses 20 trading days the stocks have.
- A pre-registration is cheap insurance. Writing the thresholds down first is what makes
  "no evidence of edge" a result instead of a disappointment.

## How this was built

I built this with AI tools: Claude Code as the orchestrator and reviewer, and Gemini
(through Antigravity) for implementation and for an independent adversarial review. I
kept the rule that every number in this README comes from a committed command, and every
review finding had to fail a test before it was fixed.

## Not investment advice

This is a software engineering and research project. Nothing here is a recommendation to
trade anything.
