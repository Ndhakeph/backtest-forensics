# Related work

Look-ahead checkers are common, and several projects go further. This page credits the ones
found, by name, and says how this project differs. It is based on what each project
publishes; none was run side by side with this one. Last checked on 27 December 2026.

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

## What this project claims

A black-box certifier for a full engine that keys its forbidden fields to each fill rule,
checks fills, costs and corporate actions against outside facts, and publishes what it
misses, including two blind tests it did not ace. The combination was not found in this
search. That is not a claim that it does not exist.
