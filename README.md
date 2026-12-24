# backtest-forensics

**A trading backtest can lie. This tool cross-examines it, and then proves that its own checks work.**

![CI](https://github.com/Ndhakeph/backtest-forensics/actions/workflows/ci.yml/badge.svg)
![Python 3.10 to 3.12](https://img.shields.io/badge/python-3.10%20to%203.12-blue)
![Core: stdlib only](https://img.shields.io/badge/core-stdlib%20only-informational)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A backtest replays a trading strategy on past prices to show what it would have earned.
Small bugs make the result look far better than it was: reading a price before it was
printed, skipping fees, crediting a dividend twice. The code runs, the chart goes up, and
nobody notices.

You hand this tool a backtest as a function. It changes data the strategy should not have
seen yet and watches whether past trades move. It rebuilds the cash, fees, dividends and
metrics from the market's own data. Then it writes a report: PASS, FAIL or NO-EVIDENCE,
with the reason. It is meant for whoever has to decide if a backtest can be believed, such
as an engineering or risk team at a broker or an algo platform.

![Why a naive backtest reported Sharpe 1.01 when the audited one earns 0.50](reports/case-study/waterfall.svg)

*Real data: an RSI strategy on eight NSE large caps, 2010 to 2025. The naive backtest reports
a Sharpe ratio (return per unit of risk) of 1.01. Audited, the same strategy earns 0.50. The
chart splits the gap across six planted bugs. Half of it is one bug, counting 365 trading
days in a year (M1); most of the rest is missing fees (COSTS).*

## The 30-second result

| Question | Answer | Evidence |
|---|---|---|
| Does it catch the bugs it was built for? | 27 of 27 planted bugs, each through the check that should catch it | `btf mutants` |
| Does it catch bugs written by someone else, unseen? | **11 of 15** on a blind test. The misses are now fixed or documented | [blind test](reports/blind-test/README.md) |
| Does it accuse honest backtests? | 0 of 11 in the catalogue, 0 of 7 in the blind test, 0 of 132 in the stress test | [stress test](reports/stress.md) |
| How much does the usual look-ahead check catch alone? | 4 of the 27, and 4 of the 14 that use information too early | `btf mutants` |
| Did the case study's best strategy have an edge? | No evidence of one after costs: Deflated Sharpe 0.65, threshold 0.95 | [case study](reports/case-study/report.md) |

The blind number is the one to quote for detection. The 27 of 27 is a regression suite: nine
of those bugs got past an earlier version and are caught because I then fixed it.

**Words used below.** A *fill* is one simulated trade. *Look-ahead* means using information
before it existed. *Sharpe ratio* is return per unit of risk. *Deflated Sharpe Ratio* (DSR) is
the probability that the true Sharpe beats what the best of that many unskilled strategies
would show by luck.
*Shapley values* split a total fairly between causes that interact. Codes such as T5 or
L2-fees name one planted bug or one check; [docs/methodology.md](docs/methodology.md)
explains them all.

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

## Check your own backtest

Wrap your engine in one function that takes a `Market` and returns a `RunRecord`: the
decisions, the fills, the daily ledger and the metrics you report.

```python
# mybacktest.py
from btforensics.data import Market
from btforensics.engine import RunRecord

def run(market: Market) -> RunRecord:
    ...  # call your engine on `market`, then copy its output into the record
```

```bash
uv run btf certify mybacktest:run --market fixture_gbm --costs nse-delivery --out out/mine
```

`--market` takes a synthetic fixture or your own data manifest. `--costs nse-delivery` also
holds every fill to the dated NSE delivery charges. The command exits 1 on a FAIL, so it can
gate a CI pipeline, and 2 if it could not reach a verdict. `ForeignEngine` in
[scripts/stress.py](scripts/stress.py) is a worked example: a second engine, sharing no code
with the one in this repo, written against the record format alone.

## What it does

```mermaid
flowchart LR
    D["Raw prices, actions, rates<br/>each with a print time"] --> B["Your backtest<br/>Market to RunRecord"]
    B --> C["Certifier: 5 probes,<br/>10 ledger and metric invariants"]
    K["Mutant catalogue<br/>27 defects, 11 controls,<br/>3 blind spots"] --> C
    B --> F["Full factorial<br/>Shapley, two ways"]
    B --> S["PSR, DSR, PBO,<br/>bootstrap"]
    C --> R["btf certify report"]
    F --> W["Waterfall"]
    S --> V["Verdict"]
```

1. **Is it causal?** Perturb what printed later; past decisions and fills must not move.
2. **Do the books balance, against outside facts?** Cash, positions and equity are replayed.
   Dividends are recomputed from the market's own corporate actions, fees are held to a
   dated schedule, declared slippage must be paid, and every fill must follow from a
   declared decision. A record that is consistent with itself but false still fails.
3. **Does the certifier work?** Each planted bug states the verdict and the exact checks it
   must fail. Clean controls must pass, and three blind spots are listed because they do.
4. **How much did each bug inflate the result?** Every on/off combination of the bugs is
   run, and Shapley values split the gap fairly between them, computed by two methods that
   agree to 1e-9.
5. **What survives honest statistics?** The Deflated Sharpe Ratio at a trial count declared
   in advance, the Probability of Backtest Overfitting, and a stationary bootstrap.
6. **What can daily data not tell you?** When a bar touches both a stop and a target, both
   orders are run and the result is an interval.

The report grades each finding by severity, lists what could not be tested, and says what a
PASS can still miss at the sample size used.

## Quickstart (synthetic data, no network)

```bash
git clone https://github.com/Ndhakeph/backtest-forensics && cd backtest-forensics && uv sync
uv run btf certify btforensics.examples:same_open_leak --market fixture_gbm --out out/leak
uv run btf mutants --r 32 --seed 0      # the whole catalogue, a few minutes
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
| Certificate | FAIL: F-future, L2-fees, L4-range, M-recompute | PASS |

- **The certificate names the bugs.** The naive version fails four checks, and each one
  points at a planted bug: L2-fees at the missing charges (COSTS), L4-range at stops filled
  at a price the market jumped over (X1), M-recompute at the 365-day year (M1), and F-future
  at the split adjustment (T5). The audited version passes all of them.
- **What each bug was worth.** Of the 0.51 gap in Sharpe, M1 is +0.26, COSTS +0.18 and X1
  +0.07. T3, T5 and T6 are exactly 0. In money (log return) M1 is 0 too: it inflates the
  headline and earns nothing.
- **A real leak can be worth nothing.** T5 does read the future, since it adjusts old prices
  using later closes. It changes no result here, because every signal in the grid ignores a
  uniform price scale. Finding a bug and knowing what it cost are separate jobs.
- **Verdict: no evidence of edge after costs.** I tried 15 variants, so the best one looks
  good partly by luck. The Deflated Sharpe Ratio corrects for that and gives 0.65, against
  the 0.95 I had set in advance. It stays below 0.95 under every sensitivity in the report.
  The ranking of the variants did hold up out of sample (Probability of Backtest Overfitting
  0.05); the winner is simply not strong enough.
- **Survivorship:** these are today's large caps, chosen with hindsight. Every return above
  is biased upward.

## How the certifier is itself tested

Every catalogue row is a small change to the reference engine, with the verdict and the
failing checks it must produce. All 41 rows match on seeds 0 to 14.

| Family | Checks | Catches | Only it catches | Still caught without it |
|---|---|---|---|---|
| Future-only (the usual check) | F-future, F-truncate | 4/27 | 0 | 27/27 |
| Fill-time rule | F-samebar, F-aux, F-actions | 12/27 | 6 | 21/27 |
| Ledger and metric invariants | 10 invariants | 17/27 | 15 | 12/27 |

- **Caught only by the fill-time rule:** T4 (same-open fill), X4 (same-close fill), X5
  (volume cap from the same bar), R1 (close fill sized by same-bar volume), R2 (a stop
  that peeks at the close), R5 (a leak on the first trading bar).
- **Caught only by invariants:** L1 to L5 (ledger bugs), X1 and X3 (fills outside the
  bar), M1 and M2 (metric bugs), R3 and R6 (records that hide or fake their decisions), R4
  (equity marked at the high), R7 (dividends doubled), R8 (slippage claimed, not paid), R9
  (no fees).
- **Survivors by design:** T7 reads data captured outside the Market it is given. K1 is
  vendor-adjusted input, which only the loader's split-jump check catches. T8 withholds a
  close order until the close suits it, which looks the same as a cash or volume limit.
- **R1 to R9 got through first.** A Gemini model, asked to break the code, found R1 to R6.
  R7 to R9 came from the blind test. Each became a failing test before it was fixed.

**Blind test.** A separate AI session that had not worked on the certifier wrote 15 broken
and 7 honest backtests, hashed the file, and only then scored it: 11 of 15 caught, no false
alarm. Three misses showed real gaps: doubled dividends, unpaid slippage and missing fees.
The fourth, a leak on month starts only, was missed by sampling luck. On that set the usual
check found every timing leak that this tool found, so it is no evidence for the fill-time
rule; the catalogue is.

**Stress test.** `scripts/stress.py` runs 132 honest backtests (four strategies, five
markets, five execution settings, several cost models and account sizes, and the second
engine) and 18 broken ones outside the catalogue. No honest one fails, and 17 of 18 broken
ones are caught. The one that passes leaks on 1 bar in 60, too rarely for 32 draws.

## Why this matters in India now

Under SEBI's retail algo framework (circular SEBI/HO/MIRSD/MIRSD-PoD/P/CIR/2025/0000013,
in force for all brokers from 1 April 2026) each algo offered through a broker needs the
exchange's permission, and a provider of black-box algos must also register as a research
analyst and keep a research report on each one. SEBI's Past Risk and Return Verification
Agency, in regular service since May 2026, verifies returns from executed trades. As I read
them, neither one tests a backtest. This tool satisfies no regulation, and its report is for
internal review, not for advertising returns.

## Related work, and exactly how this differs

Look-ahead checkers are now common. Credit, by name:

| Work | What it already does | What this adds |
|---|---|---|
| [freqtrade lookahead-analysis](https://www.freqtrade.io/en/stable/lookahead-analysis/) | Re-runs a strategy on truncated data and compares signals | Engine-level fills and ledger, field by field |
| [manifoldbt](https://github.com/manifoldbt/manifoldbt) | Corrupts every bar after K; bit-identical equity before K | Cut by field print time within a bar; mutation-tested probe set |
| Metrand ("Backtest audit", Oct 2026), [Rearview](https://rearview.page/docs/verification) | Cut and perturbation replays, planted engine mistakes, a second engine | Per-fill-rule forbidden fields; a published detection matrix |
| [Monte-Neo](https://github.com/NeoZorK/Monte-Neo) | Truncation and perturbation probes, costs and delay from its own engine, a public suite of lying strategies and honest controls run on every build | Audits the fills and ledger your engine produced, instead of re-simulating positions |
| [leakseed](https://github.com/h-a-forster/leakseed) | 184 pairs of leaky and clean scripts; scores seven static linters it did not write | Runtime checks, and defects in fills, costs and ledgers. Theirs is the stronger independent test design |
| [AlphaAudit](https://github.com/Ashwin-aadi/Trivijaya-Quant-Research) | Audits machine-written strategies on Indian equities: static leak rules, statutory costs, DSR over a trial ledger | Black-box and engine-level, so it needs no access to the strategy's source |
| Fonseca, [arXiv 2607.04958](https://arxiv.org/abs/2607.04958) | Look-ahead freedom as temporal non-interference; shows two-run detectors miss many leaks | An empirical, field-granular test that publishes what it misses |
| AITT (Zenodo 10.5281/zenodo.22049284) | Perturbs the same-day close on toy position functions | Applied to a full engine, every post-fill field, close fills |
| [backtest-bias-suite](https://github.com/Yuming-Yang/backtest-bias-suite) | Reference engine with 8 one-bug mutants | Equivalent and blind-spot rows, reviewer-found rows, measured per-probe power |
| peekahead, qaudit, backtest-audit-kit | Feature-level corruption; planted scenarios with PSR/DSR; ledger lint | Engine-level certification with expected failure mechanisms |
| Moehle, Boyd and Ang, [arXiv 2102.05799](https://arxiv.org/abs/2102.05799) | Exact Shapley attribution over on/off investment-process features | Applied to backtest defects, with a Harsanyi cross-check |
| skfolio, pypbo | PSR, DSR, PBO | Used, not claimed |

The narrowed claim: a black-box certifier for a full engine that keys its forbidden fields
to each fill rule, checks fills, costs and corporate actions against outside facts, and
publishes what it misses, including a blind test it did not ace. That is "not found in my
search", never "does not exist". I read these projects; I have not run them side by side.

## Limitations

- A PASS means no leak was found at the measured power, not that none exists. At the
  default 32 draws, a leak on 1% of bars escapes a given probe about 72% of the time. The
  report prints this table; raise `--r` to shrink it.
- Fee levels are checked only when you pass `--costs`, and the one schedule included is NSE
  equity delivery. Without it, a backtest that charges nothing passes, and the report says
  that fees were not checked.
- The certifier sees only what reaches it through `Market`. Data captured elsewhere (T7) or
  adjusted before loading (K1) is outside its reach, and so is a close order held back by
  its own close (T8).
- Your engine must be repeatable and able to write a `RunRecord`. A plain list of trades is
  not enough yet.
- Daily bars only: no auctions, circuit limits, queue position, partial fills or T+1
  settlement mechanics.
- The case study uses a hindsight universe (survivorship) and a constant 6.5% risk-free
  rate (5% and 8% as sensitivity), not the T-bill series.
- The catalogue is hand-built. It is evidence about these bugs, not about bugs in general.
  The blind set is small and now spent.

## Reproduce everything

```bash
make check        # ruff, mypy --strict, 572 tests (98.6% coverage), provenance scan
make mutants      # the 41-row catalogue
make stress       # the honest and broken backtests outside it
make reproduce    # refetch, verify SHA-256 against data/manifest.json, mutants, case study
```

Market data is never committed; `data/manifest.json` pins every file by SHA-256, and
`make reproduce` stops if Yahoo has revised any of them (a refetch on 18 Dec 2026 matched
all 10 files). The method behind every number is in
[docs/methodology.md](docs/methodology.md), written for a reader who is not a quant.

## What I learned

- Detection and magnitude are different questions. The split-adjustment leak is real
  and worth nothing here; what moved the number was a fee model and a calendar.
- The engine is easier to write than the checker that keeps it honest. Outsiders found nine
  ways past mine, and the worst ones were not clever leaks. They were records that agreed
  with themselves and were wrong.
- A perfect score on your own test suite measures the suite. The blind test was the first
  number I believed, and it was 11 of 15.
- Vendor data needs its own checks: Yahoo's "unadjusted" prices are split-adjusted, and
  its index series silently misses 20 trading days the stocks have.
- Writing the thresholds down first is what makes "no evidence of edge" a result instead of
  a disappointment.

## How this was built

I built this with AI tools: Claude Code for orchestration, implementation and review, and
Gemini (through Antigravity) for implementation and adversarial review. I kept two rules:
every number in this README comes from a committed command or report, and every review
finding had to fail a test before it was fixed.

## Not investment advice

This is a software engineering and research project. Nothing here is a recommendation to
trade anything.
