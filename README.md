# backtest-forensics

**Independent validation for automated trading systems. It cross-examines the backtest behind
a strategy, then tests its own checks and publishes what they miss.**

![CI](https://github.com/Ndhakeph/backtest-forensics/actions/workflows/ci.yml/badge.svg)
![Python 3.10 to 3.12](https://img.shields.io/badge/python-3.10%20to%203.12-blue)
![Core: stdlib only](https://img.shields.io/badge/core-stdlib%20only-informational)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Before an automated strategy trades real money, someone other than its author should check
the evidence for it. That evidence is a backtest: the strategy replayed on past prices to
show what it would have earned. Small bugs make the result look far better than it was:
reading a price before it was printed, skipping fees, crediting a dividend twice. The code
runs, the chart goes up, and nobody notices.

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
| Does it catch bugs written by someone else, unseen? | **25 of 30**, then fixed. An earlier blind test: 11 of 15 | [blind test 2](reports/blind-test-2/README.md), [blind test 1](reports/blind-test/README.md) |
| Does it accuse honest backtests? | **1 of 16** in that blind test, then fixed; 0 of 7 in the earlier one. Now 0 of 172 in the stress test | [stress test](reports/stress.md) |
| Does it work on an engine I did not write? | At first, no: it failed 10 of 10 honest runs on Backtesting.py. Now 0 of 17, and it catches a real bug in an older release | [real engine](reports/real-engine/README.md) |
| Does it catch the bugs it was built for? | 36 of 36 planted bugs, each through the check that should catch it | `btf mutants` |
| How much does the usual look-ahead check catch alone? | 4 of the 36, and 4 of the 19 that use information too early | `btf mutants` |
| Did the case study's best strategy have an edge? | No evidence of one after costs: Deflated Sharpe 0.65, threshold 0.95 | [case study](reports/case-study/report.md) |

The blind numbers are the ones to quote. The 36 of 36 is a regression suite: 18 of those
bugs got past an earlier version and are caught because I then fixed it.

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
| stop, target | 09:15 | open, high, low, and only to see that the level was touched | close, volume |
| close | 15:30 | close | high, low, volume |

It checks the rule by perturbing exactly the forbidden fields and demanding bit-identical
decisions and fills. The usual open-source check corrupts whole bars after a cut and
compares by bar index, so a strategy that decides on today's close and fills at today's
open is invisible to it. Here is that case in two commands:

```bash
uv run btf certify btforensics.examples:reference      --market fixture_gbm --out out/clean   # PASS, exit 0
uv run btf certify btforensics.examples:same_open_leak --market fixture_gbm --out out/leak    # FAIL, exit 1
```

The leak passes F-future (the common check) and fails F-samebar and F-sweep, the two that
apply the rule above. F-samebar does it at random bars. F-sweep does it at every bar, so a
leak that shows on a single day of the sample is caught too.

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
gate a CI pipeline, and 2 if it could not reach a verdict. F-sweep reruns your backtest about
twice per bar; on a slow engine, `--sweep 200` limits it to 200 bars.

[scripts/real_engine.py](scripts/real_engine.py) is a worked example: an adapter for
Backtesting.py. If your library defines Sharpe or CAGR its own way, declare it in
`RunRecord.conventions` (today `sharpe:compounded` and `cagr:calendar`).

## What it does

```mermaid
flowchart LR
    D["Raw prices, actions, rates<br/>each with a print time"] --> B["Your backtest<br/>Market to RunRecord"]
    B --> C["Certifier: 6 probes,<br/>10 ledger and metric invariants"]
    K["Mutant catalogue<br/>36 defects, 15 controls,<br/>4 blind spots"] --> C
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
   must fail. Clean controls must pass, and four blind spots are listed because they do.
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
uv run btf mutants --r 32 --seed 0      # the whole catalogue, about 6 minutes on 4 cores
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
| Certificate | FAIL: F-future, F-sweep, L2-fees, L4-range, M-recompute | PASS |

- **The certificate names the bugs.** The naive version fails five checks, and each one
  points at a planted bug: L2-fees at the missing charges (COSTS), L4-range at stops filled
  at a price the market jumped over (X1), M-recompute at the 365-day year (M1), and F-future
  and F-sweep at the split adjustment (T5). The audited version passes all of them.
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
failing checks it must produce. All 55 rows match on seeds 0 to 14.

| Family | Checks | Catches | Only it catches | Still caught without it |
|---|---|---|---|---|
| Future-only (the usual check) | F-future, F-truncate | 4/36 | 0 | 36/36 |
| Fill-time rule | F-samebar, F-aux, F-actions, F-sweep | 16/36 | 9 | 27/36 |
| Ledger and metric invariants | 10 invariants | 23/36 | 20 | 16/36 |

- **Caught only by the fill-time rule:** T4 (same-open fill), X4 (same-close fill), X5
  (volume cap from the same bar), R1 (close fill sized by same-bar volume), R2 (a stop
  that peeks at the close), R5 (a leak on the first trading bar), R10 (a leak that ends
  before the first trade), R16 (a profit target filled at the day's high), R17 (data used
  before it is published).
- **Caught only by invariants:** L1 to L5 (ledger bugs), X1 and X3 (fills outside the
  bar), M1 and M2 (metric bugs), R3 and R6 (records that hide or fake their decisions), R4
  (equity marked at the high), R7 (dividends doubled), R8 (slippage claimed, not paid), R9
  (no fees), R12 and R13 (ledger rows left out), R14 (interest paid once per symbol), R15
  (cash overdrawn during the day), R18 (orders larger than the market's volume).
- **Survivors by design:** T7 reads data captured outside the Market it is given. K1 is
  vendor-adjusted input, which only the loader's split-jump check catches. T8 withholds a
  close order until the close suits it, which looks the same as a cash or volume limit. T9
  drops an affordable order without a word.
- **R1 to R18 got through first.** Gemini models, asked to break the code, found R1 to R6
  and R10 to R15. R7 to R9 and R16 to R18 came from the blind tests. Each became a failing
  test before it was fixed.

**Blind tests.** Twice, a separate AI session that had not worked on the certifier wrote
backtests, hashed the files, and only then scored them. The first set gave 11 of 15 caught
and 0 of 7 honest ones accused. The second, on its own engine, gave 25 of 30 caught, 1 of 16
accused and 3 of 16 left undecided. In the second, two leaks were caught by the fill-time
rule and missed by the usual check: buying the open because the day's high broke out, and
sizing by the fill bar's close. Every miss and the false alarm have since been fixed, so both
sets are spent, and a new number needs a new set.

**A real engine.** Backtesting.py is a public library that I did not write. The certifier
first failed all 10 honest runs I gave it, because it knew only its own definitions of Sharpe
and CAGR. Now 0 of 17 fail on the current release (0.6.6). All 17 fail on 0.6.5, for a real
bug: it reports a CAGR of 2.9% where its own equity curve earns 4.2% a year.

**Stress test.** `scripts/stress.py` runs 172 honest backtests (four strategies, five
markets, seven execution settings, several cost models and account sizes, and a second engine
that shares no code with the reference one) and 20 broken ones outside the catalogue.
No honest one fails, and all 20 broken ones are caught, including a leak on 1 bar in 250 that
only F-sweep sees. I wrote this set myself, so it guards against regressions; it is not blind.

## Why this matters in India now

Under SEBI's retail algo framework (circular SEBI/HO/MIRSD/MIRSD-PoD/P/CIR/2025/0000013,
in force for all brokers from 1 April 2026) each algo offered through a broker needs the
exchange's permission, and a provider of black-box algos must also register as a research
analyst and keep a research report on each one. SEBI's Past Risk and Return Verification
Agency, in regular service since May 2026, verifies past returns: from actual trades for
algos, and from the recommendations they submitted for advisers and research analysts. As I
read them, neither one tests a backtest. This tool satisfies no regulation, and its report is for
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
| [falsify](https://github.com/ysxfqz/falsify-web) | Rebuilds equity from any engine's trade, equity and price files, in the browser; 21 checks, three verdicts | Reruns the backtest on changed data, so it can see look-ahead; needs a callable, which falsify does not |
| [strategy-audit](https://github.com/Shivanshu49/strategy-audit) | Look-ahead by hiding later data, Deflated Sharpe, walk-forward and cost stress, with NSE and MCX futures charges | Checks the engine's fills and ledger, not a signal series |
| peekahead, qaudit, backtest-audit-kit | Feature-level corruption; planted scenarios with PSR/DSR; ledger lint | Engine-level certification with expected failure mechanisms |
| Moehle, Boyd and Ang, [arXiv 2102.05799](https://arxiv.org/abs/2102.05799) | Exact Shapley attribution over on/off investment-process features | Applied to backtest defects, with a Harsanyi cross-check |
| skfolio, pypbo | PSR, DSR, PBO | Used, not claimed |

The narrowed claim: a black-box certifier for a full engine that keys its forbidden fields
to each fill rule, checks fills, costs and corporate actions against outside facts, and
publishes what it misses, including two blind tests it did not ace. That is "not found in my
search", never "does not exist". I read what these projects publish; I have not run them side
by side.

## Limitations

- A PASS means no leak was found, not that none exists. F-sweep tests every bar, each
  against two futures turned against what really happened. A leak that would decide the same
  in both escapes it. With `--sweep` lower than the number of bars, a leak on the bars left
  out is seen only if a random draw lands there: at 32 draws, one on 1% of bars escapes a
  given probe about 72% of the time. The report says how many bars were covered.
- Fee levels are checked only when you pass `--costs`, and the one schedule included is NSE
  equity delivery. Without it, a backtest that charges nothing passes, and the report says
  that fees were not checked.
- The certifier sees only what reaches it through `Market`. Data captured elsewhere (T7) or
  adjusted before loading (K1) is outside its reach, and so is a close order held back by
  its own close (T8). An order the engine drops silently is not named either (T9).
- Two definitions of Sharpe and CAGR each are known. An honest engine that uses a third will
  fail M-recompute.
- Strategies driven by a language model can pass while leaking, in two ways. A model that saw
  these prices in training remembers them, and no change to the input data shows that. And
  replies cached by date and ticker come back unchanged when the data change, which hides
  even a plain leak. I checked both with scripted stand-ins, not with a real model. A
  strategy whose answers vary between runs is refused, and one certificate reruns the
  backtest about 800 times on 300 bars, so live model calls are not practical.
- Your engine must be repeatable and able to write a `RunRecord`. A plain list of trades is
  not enough yet.
- Daily bars only: no auctions, circuit limits, queue position, partial fills or T+1
  settlement mechanics.
- The case study uses a hindsight universe (survivorship) and a constant 6.5% risk-free
  rate (5% and 8% as sensitivity), not the T-bill series.
- The catalogue is hand-built. It is evidence about these bugs, not about bugs in general.
  The blind sets are small, written by AI models, and now spent.
- On the 3,949-bar case study F-sweep covers 256 bars per certificate; all of them would
  take hours.

## Reproduce everything

```bash
make check        # ruff, mypy --strict, 572 tests (98.0% coverage), provenance scan
make mutants      # the 55-row catalogue
make stress       # the honest and broken backtests outside it
make real-engine  # honest runs on Backtesting.py
make reproduce    # refetch, verify SHA-256 against data/manifest.json, mutants, case study
```

Market data is never committed; `data/manifest.json` pins every file by SHA-256, and
`make reproduce` stops if Yahoo has revised any of them (a refetch on 18 Dec 2026 matched
all 10 files). The method behind every number is in
[docs/methodology.md](docs/methodology.md), written for a reader who is not a quant.

## What I learned

- Detection and magnitude are different questions. The split-adjustment leak is real
  and worth nothing here; what moved the number was a fee model and a calendar.
- The engine is easier to write than the checker that keeps it honest. Outsiders found 18
  ways past mine, and the worst ones were not clever leaks. They were records that agreed
  with themselves and were wrong.
- A perfect score on your own test suite measures the suite. The blind tests were the first
  numbers I believed: 11 of 15, then 25 of 30.
- A false alarm costs more than a miss. My tool called ten honest runs of a well-known
  library broken before I tried it on anything but my own engine.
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
