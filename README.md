# backtest-forensics

**Independent validation for automated trading strategies. It checks whether the backtest
behind a strategy can be believed, then tests its own checks and publishes what they miss.**

[![CI](https://github.com/Ndhakeph/backtest-forensics/actions/workflows/ci.yml/badge.svg)](https://github.com/Ndhakeph/backtest-forensics/actions/workflows/ci.yml)
![Python 3.10 to 3.12](https://img.shields.io/badge/python-3.10%20to%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![One strategy, before and after its backtest is audited: a Sharpe ratio of 1.01 falls to 0.50](reports/case-study/headline.svg)

A textbook strategy on eight large Indian stocks, 2010 to 2025. I planted the bugs, to measure
what each one was worth. [The full story is below](#what-it-found-on-real-data).

Before a trading strategy runs with real money, someone replays it on past prices to see what
it would have earned. That replay is a **backtest**, and small bugs make it look far better
than it was: reading a price before it was printed, forgetting fees, counting a dividend
twice. Nothing crashes. The chart goes up, and nobody notices.

This tool takes a backtest as a Python function and cross-examines it:

- It **changes data the strategy should not have seen yet**, reruns the backtest, and checks
  that no earlier trade moves. If one does, the strategy was reading the future.
- It **rebuilds the cash, fees, dividends and metrics** from the market's own data and
  compares them with what the backtest reported.
- It **writes a report** that says PASS, FAIL or NO-EVIDENCE, and why. NO-EVIDENCE means a
  check had nothing to test, for example because the strategy never traded.

In a blind test it caught **25 of 30** broken backtests and wrongly accused **1 of 16** honest
ones. What it still misses is listed under [Limitations](#limitations).

It is for whoever has to decide if a backtest can be trusted, such as an engineering or risk
team at a broker, a bank or an algo platform. It works on daily prices.

## See it catch a cheat

One command, with [uv](https://docs.astral.sh/uv/) installed. It needs no market data and no
clone. The example strategy decides using today's closing price, then buys at today's opening
price, hours earlier.

```bash
uvx --from git+https://github.com/Ndhakeph/backtest-forensics btf certify \
  btforensics.examples:same_open_leak --market fixture_gbm --out out/leak
```

```text
btf certify: FAIL (F-samebar, F-sweep); out/leak/report.md
```

Three of the sixteen checks in the report, in plain words:

| Check | Verdict | Detail |
|---|---|---|
| F-future: change every later day | PASS | 0 of 32 changes moved a past trade |
| F-samebar: at random trades, change what prints later that same day | **FAIL** | 9 of 29 random changes moved a trade or decision |
| F-sweep: on every day, turn whatever prints later against what really happened | **FAIL** | 278 of 300 days leak |

The first row is the usual way to look for this kind of bug, and it sees nothing wrong: the
strategy never reads tomorrow, only later today.

## How it works

```mermaid
flowchart LR
    D["Prices, dividends, rates<br/>each with a print time"] --> B["Your backtest"]
    B --> C["Certifier<br/>6 causal probes<br/>10 ledger and metric checks"]
    K["Catalogue<br/>36 planted bugs<br/>15 honest controls<br/>4 known blind spots"] -->|tests| C
    C --> R["Report:<br/>PASS, FAIL or NO-EVIDENCE"]
    B --> F["Every on/off mix<br/>of the planted bugs"] --> W["What each bug<br/>was worth"]
    B --> S["Statistics that allow<br/>for luck"] --> V["Is there an edge?"]
```

1. **Is it causal?** Six probes change data that printed later. Earlier decisions and trades
   must not move.
2. **Do the books balance against outside facts?** Ten checks replay cash, positions and
   equity, recompute dividends from the market's own records, and require every trade to
   follow from a declared decision. A record that agrees with itself but is false still fails.
3. **What did each bug cost?** Every on/off combination is run, and Shapley values (a way to
   share a total fairly between causes that interact) split the gap between the bugs.
4. **Is the result more than luck?** The Deflated Sharpe Ratio allows for the number of
   attempts, which is declared in advance. The Probability of Backtest Overfitting asks how
   often the best variant on one half of the data falls below the middle on the other half.

### The rule behind the first step

Every price carries the time it printed. On the NSE that is 09:15 for the open and 15:30 for the
high, low, close and volume; a dividend counts from its announcement. A *fill* is one simulated
trade. One rule follows.

> Nothing that prints at or after a decision's execution time may change that decision.
> Nothing outside a fill rule's declared inputs may change the fill.

| An order that fills at | Must be decided before | Its price may use | Nothing may use |
|---|---|---|---|
| the open | 09:15 | open | high, low, close, volume |
| a stop or target level | 09:15 | open; high and low only to see that the level was touched | close, volume |
| the close | 15:30 | close | high, low, volume |

The tool changes exactly the forbidden values and demands identical decisions and trades.

The core uses only the Python standard library, so the whole certification path can be read
without knowing pandas. Codes such as T5 or L2-fees each name one planted bug or one check.
[docs/methodology.md](docs/methodology.md) explains them all, for a reader who is not a quant.

## Results

| Question | Answer | Evidence |
|---|---|---|
| Does it catch bugs it was not built for? | **25 of 30** in a blind test written by a separate AI session, and 11 of 15 in an earlier one. The misses were then fixed | [blind test 2](reports/blind-test-2/README.md), [blind test 1](reports/blind-test/README.md) |
| Does it accuse honest backtests? | **1 of 16** in that blind test, with 3 more left undecided; 0 of 7 in the earlier one. After the fixes, 0 of 172 in a stress test I wrote | [stress test](reports/stress.md) |
| Does it work on an engine I did not write? | Not at first: it failed 10 of 10 honest runs on Backtesting.py. Once it knew that library's definitions, 0 of 17, and it catches a real bug in an older release | [real engine](reports/real-engine/README.md) |
| Are its own formulas right? | Another AI worked out 757 values from a written specification, and all match: 151 statistics and 606 trading charges. It left 346 more charges blank | [recalculation](reports/recalculation/README.md) |
| Does it catch every bug planted for it? | 36 of 36, each through the check that should catch it. 18 of them got past an earlier version first | `btf mutants` |
| How many does the usual look-ahead check catch alone? | 4 of those 36 | `btf mutants` |

The blind numbers are the ones to quote. The 36 of 36 only shows that known bugs stay caught.

## What it found on real data

I ran 15 variants of three textbook strategies on eight large Indian (NSE) stocks, 2010 to
2025. I committed the [plan](reports/preregistration.md) before computing any result: the
stocks, the variants, the pass mark, and the six bugs to plant in a "naive" version. The best
naive variant buys when a stock looks oversold (an RSI rule). Its backtest reports a Sharpe
ratio (return per unit of risk) of 1.01. Audited, the same strategy earns 0.50.

| | Naive | Audited |
|---|---:|---:|
| Sharpe ratio, as the backtest reports it | 1.01 | 0.50 |
| Yearly return (log) | 18.0% | 14.0% |
| Certificate | FAIL, on 5 checks | PASS |

The codes in brackets match the [detailed chart](reports/case-study/waterfall.svg).

- **Half the gap is a calendar.** Counting 365 trading days in a year and not 252 (M1) adds 0.26
  to the Sharpe ratio and no money at all. It scales the ratio up, and it spreads the 6.5%
  risk-free rate over too many days. Missing fees (COSTS) add 0.18, and stops filled at a price
  the market had jumped over (X1) add 0.07.
- **A real leak can be worth nothing.** The naive version also adjusts old prices for later
  stock splits (T5). The tool catches it, and here it changes no result, because these signals
  ignore the scale of the price. Finding a bug and knowing what it cost are separate jobs. T3
  and T6 change nothing either: no variant uses the z-score that T3 spoils, and the interest
  rate that T6 reads too early is constant here.
- **The verdict is no evidence of an edge.** Try 15 variants and the best one looks good
  partly by luck. The Deflated Sharpe Ratio corrects for that. It gives a 0.65 probability that
  the true Sharpe ratio beats the best score expected from 15 independent strategies with no
  skill. I had set the pass mark at 0.95. These variants are related, so 15 is a strict count,
  but every looser count in the report also stays below 0.95.
- **Even the audited return is too high.** These are today's large companies, picked with
  hindsight.

The [full report](reports/case-study/report.md) has every check, variant and sensitivity.

## Check your own backtest

Wrap your engine in one function that takes a `Market` and returns a `RunRecord`: the
decisions, the trades, the daily ledger and the metrics you report.

```python
# mybacktest.py
from btforensics.data import Market
from btforensics.engine import RunRecord


def run(
    market: Market,
) -> RunRecord: ...  # call your engine on `market`, then copy its output into the record
```

Then, from the folder that holds that file:

```bash
uvx --from git+https://github.com/Ndhakeph/backtest-forensics btf certify \
  mybacktest:run --market fixture_gbm --costs nse-delivery --out out/mine
```

- `--market` takes a built-in synthetic market or your own data manifest.
- `--costs nse-delivery` also holds every trade to the charges on ordinary (delivery) share
  trades on India's National Stock Exchange, by date.
- The command exits with 1 on a FAIL and 2 if the backtest could not be run or repeated, so it
  can gate a CI pipeline. Add `--fail-on minor` to fail on NO-EVIDENCE too.
- F-sweep reruns the backtest about twice per bar (one day of prices). On a slow engine,
  `--sweep 200` limits it to 200 bars.

[scripts/real_engine.py](scripts/real_engine.py) is a worked example for Backtesting.py. If
your library defines Sharpe or CAGR (annual growth) its own way, declare it in
`RunRecord.conventions`.

## How the tool itself is tested

**A catalogue of 55 backtests.** Each is a small change to a reference engine with a declared
verdict: 36 planted bugs, 15 honest controls and 4 blind spots that are known to pass. All 55
come out as declared on 15 random seeds. Removing one family of checks at a time shows what
each is for:

| Family | Catches | Only it catches | Still caught without it |
|---|---:|---:|---:|
| Change later days (the usual check) | 4 of 36 | 0 | 36 of 36 |
| The fill-time rule above | 16 of 36 | 9 | 27 of 36 |
| Ledger and metric checks | 23 of 36 | 20 | 16 of 36 |

**Two blind tests.** Each time, a separate AI session that had not worked on the checks wrote the
backtests and hashed the files before anything was scored.

| | Broken ones caught | Honest ones accused | Honest ones undecided |
|---|---:|---:|---:|
| First set | 11 of 15 | 0 of 7 | 0 of 7 |
| Second set | 25 of 30 | 1 of 16 | 3 of 16 |

The nine misses came from six gaps in the checks and one leak too rare for random sampling. All
nine are caught now, one of them only with `--costs`. Both sets are spent, so a new number needs
a new set.

**Attempts to break it.** Gemini models, asked to get a broken backtest past the checks, found
12 ways, and the six gaps from the blind tests make 18. Each became a failing test before it was
fixed.

**An engine I did not write.** The tool first failed all 10 honest runs of Backtesting.py,
because it accepted only its own definitions of Sharpe and CAGR. Now 0 of 17 fail on the
current release (0.6.6). All 17 fail on 0.6.5, for a real bug in how it counts years: in the
first run it reports annual growth of 2.9% where its own equity curve earns 4.2%.

**An outside recalculation.** OpenAI's Codex worked out the statistics and trading charges from a
written specification, without this code or its answers. For the charges it had to find each
rate in the original law or circular. [All 757 values it gave
match](reports/recalculation/README.md). It left the other 346 of 1,103 blank, all of them
charges, because the sources did not settle details such as how a fraction of a paisa (a
hundredth of a rupee) is rounded.

**A stress test.** 172 honest backtests, some on a second engine that shares no code with the
first, and 20 broken ones. No honest one fails and all 20 broken ones are caught. I wrote this
set myself, so it guards against regressions and is not blind.

## Limitations

- **A PASS means no leak was found, not that none exists.** Each day is tested against two
  altered futures, and a leak that would decide the same in both escapes. With `--sweep` below
  the number of bars, a rare leak can fall on a day that was not tested; the report says how
  many were.
- **It sees only what reaches it through `Market`.** Data read from elsewhere (T7), or adjusted
  before loading (K1), is out of reach. So are an order at the close that goes ahead only
  if that close suits it (T8) and an order the engine drops silently (T9).
- **Strategies driven by a language model can pass while leaking.** A model that saw these
  prices in training remembers them. Replies cached by date and ticker do not change when the
  data change, which hides even a plain leak. I checked both with scripted stand-ins, not a
  real model. If the answers vary between runs, the tool refuses to certify, and one
  certificate needs about 800 reruns on 300 bars, so live model calls are not practical.
- **Fee levels are checked only with `--costs`,** and the one schedule included is NSE
  delivery trades. Without it, a backtest that charges nothing passes, and the report says so. The
  schedule leaves out NSE's lower charge for smaller stocks from August 2020 to March 2023, so
  it asks up to 0.0007% of the trade too much there, which is too little to cause a false
  alarm.
- **Two definitions each of Sharpe and CAGR are known.** An honest engine that uses a third
  fails.
- **Your engine must be repeatable and able to fill in a `RunRecord`.** A plain list of trades
  is not enough.
- **Daily bars only:** no auctions, circuit limits, queue position, partial fills or
  settlement mechanics.
- **The evidence is small.** The catalogue is hand-built, and the blind sets were written by AI
  models, not by practitioners. In the case study, F-sweep covers 256 of 3,949 bars, and the
  risk-free rate is a constant 6.5%, not the T-bill series.

## Related work

Look-ahead checkers are common; [freqtrade](https://www.freqtrade.io/en/stable/lookahead-analysis/)
has one built in. The closest projects to this one:

- [Monte-Neo](https://github.com/NeoZorK/Monte-Neo) probes strategies and runs a public suite
  of dishonest ones on every build. It simulates the positions itself; this tool audits the
  trades and ledger your engine produced.
- [falsify](https://github.com/ysxfqz/falsify-web) rebuilds a ledger from any engine's output
  files, with no code needed. It cannot rerun the backtest, so this tool can see leaks it
  cannot.
- [leakseed](https://github.com/h-a-forster/leakseed) scores linters it did not write on 184
  pairs of leaky and clean scripts. Its test design is more independent than mine.

[docs/related-work.md](docs/related-work.md) credits the others. I have read what these
projects publish, and have not run them side by side.

**Regulation.** Under the retail algo framework of SEBI, India's market regulator
([circular 2025/0000013](https://www.sebi.gov.in/legal/circulars/feb-2025/safer-participation-of-retail-investors-in-algorithmic-trading_91614.html),
in force for all brokers since 1 April 2026), an algo offered through a broker needs the
exchange's permission. I found no rule there that tests the backtest behind it. This tool
satisfies no regulation, and its report is for internal review, not for advertising returns.

## Reproduce everything

```bash
git clone https://github.com/Ndhakeph/backtest-forensics && cd backtest-forensics && uv sync
make check          # lint, strict types, 583 tests (98.0% coverage), provenance scan
make mutants        # the 55-row catalogue, about 6 minutes on 4 cores
make stress         # the 172 honest and 20 broken backtests
make real-engine    # honest runs on Backtesting.py
make recalculation  # the 757 values another AI worked out
make reproduce      # refetch the market data, verify it, rerun the case study
```

Market data is never committed. `data/manifest.json` pins every file by SHA-256, and
`make reproduce` stops if Yahoo has revised one.

## What I learned

- **The checker is harder to write than the engine.** AI reviewers and blind tests found 18 ways
  past mine. The worst were not clever leaks but records that agreed with themselves and were wrong.
- **A perfect score on your own tests measures the tests.** The blind tests were the first
  numbers I believed.
- **A false alarm costs more than a miss.** My tool called ten honest runs of a well-known
  library broken, and I found out only when I tried it on an engine that was not mine.
- **Vendor data needs its own checks.** Yahoo's "unadjusted" prices are split-adjusted, and its
  index series is missing 20 trading days that the stocks have.
- **Setting the pass mark first** is what makes "no evidence of an edge" a result and not a
  disappointment.

## How this was built

I set the goal and the direction, ran the outside reviews, and held publication until the
recalculation had come back. The code was written with AI tools: Claude Code for orchestration,
implementation and review, and Gemini (through Antigravity) for implementation and adversarial
review. Two rules held throughout. Every number here comes from a committed command or report,
and every review finding had to fail a test before it was fixed.

Python 3.10+, standard-library core, `mypy --strict`, property-based and mutation tests, and CI
on three Python versions. The original [design plan](docs/plan.md) is kept as a record.

This is a software engineering and research project, not investment advice.
