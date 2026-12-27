# Outside recalculation, 27 December 2026

A test suite can agree with the code because one author got both wrong in the same way. So a
different AI (OpenAI's Codex, GPT-6.3 Astra) was given a [written specification](spec.md) and
synthetic [inputs](data), and asked to work out every value from the published papers, acts
and circulars. Its folder held neither this project's code nor its answers.

| Section | Values asked | Given | Match |
|---|---:|---:|---:|
| A. One return series: Sharpe, PSR, minimum track record, Lo's correction, bootstrap | 11 | 11 | 11 |
| B. Many trials: overfitting probability, Deflated Sharpe, effective trials | 88 | 88 | 88 |
| C. Deflation from summary figures | 15 | 15 | 15 |
| D. Shapley shares | 21 | 21 | 21 |
| E. Exact binomial intervals | 16 | 16 | 16 |
| F. NSE delivery charges on 136 orders | 952 | 606 | 606 |
| **All** | **1,103** | **757** | **757** |

"Match" means equal to 1e-6 relative, to the paisa for charges, and within 0.03 for the
bootstrap, where the two sides draw different random samples.

**The 346 blanks are not matches.** They are all trading charges, and they come from four
questions that its sources did not settle:

| Charge | Blank | Open question |
|---|---:|---|
| Exchange | 78 | How a bill rounds a fraction of a paisa; 12 also depend on which stock was traded |
| IPFT | 116 | Whether it was billed separately before 2023, and rounding |
| SEBI fee | 16 | How half a paisa is rounded |
| Service tax, GST | 136 | Which lines were taxed before July 2017, and rounding |

Two gaps in this project's schedule came out of it, both now in
[methodology.md](../../docs/methodology.md), section 8: a lower NSE charge for smaller stocks
from August 2020 to March 2023, and paisa rounding described as a rule when it is a convention.

Limits: the specification fixes some choices, such as dividing by n - 1, so the match shows
that the formulas are implemented as described, not that every choice is the best one. The
certifier's checks were not part of this. [answers.json](answers.json) is the answer sheet as
it came back.

To rerun: `uv run python scripts/recalculation.py`.
