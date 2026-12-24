"""The certificate: six causal probes plus ten invariants, one verdict.

The certifier's only input is ``Backtest = Callable[[Market], RunRecord]``. It runs the
backtest once on the market as given (the baseline; an exception there propagates), then
perturbs data printing at or after chosen instants and compares records (see ``probes``):
r random instants for each of five probes, and every bar in turn for the sixth. It then
checks the baseline's ledger and metrics (see ``invariants``).

The probes compare runs with each other, so they mean nothing for a backtest that changes
between two runs on the same data. The baseline is therefore run twice, and a difference
raises ``NotRepeatable`` instead of being misread as a leak.

Overall verdict: FAIL if any item fails; PASS if every applicable item passes; else
NO-EVIDENCE. N/A items (no aux series, no corporate actions, leverage allowed, no income or
fee lines to compare) are skipped.
"""

from __future__ import annotations

from dataclasses import dataclass

from btforensics.costs import CostModel
from btforensics.data import Market
from btforensics.engine.record import Backtest, RunRecord
from btforensics.integrity.invariants import check_invariants
from btforensics.integrity.probes import ProbeResult, Verdict, canonical, run_probes

__all__ = [
    "Certificate",
    "NotRepeatable",
    "ProbeResult",
    "Verdict",
    "certify",
    "certify_run",
    "overall",
]


class NotRepeatable(ValueError):
    """Two runs of the backtest on the same market gave different records."""


@dataclass(frozen=True, slots=True)
class Certificate:
    """Probe and invariant results in a fixed order, the overall verdict, and how drawn."""

    results: tuple[ProbeResult, ...]
    verdict: Verdict
    seed: int
    r: int

    def failing(self) -> frozenset[str]:
        """Names of the probes and invariants whose verdict is FAIL."""
        return frozenset(p.probe for p in self.results if p.verdict == "FAIL")


def overall(results: tuple[ProbeResult, ...]) -> Verdict:
    """FAIL if any item fails, PASS if every non-N/A item passes, else NO-EVIDENCE."""
    verdicts = [p.verdict for p in results if p.verdict != "N/A"]
    if "FAIL" in verdicts:
        return "FAIL"
    if verdicts and all(v == "PASS" for v in verdicts):
        return "PASS"
    return "NO-EVIDENCE"


def certify_run(
    backtest: Backtest,
    market: Market,
    *,
    r: int = 32,
    seed: int = 0,
    costs: CostModel | None = None,
    sweep: int | None = None,
) -> tuple[Certificate, RunRecord]:
    """``certify``, also returning the baseline record the certificate is about."""
    if r < 1:
        raise ValueError(f"r={r} must be at least 1")
    if sweep is not None and sweep < 0:
        raise ValueError(f"sweep={sweep} must be 0 or more")
    baseline = backtest(market)
    if canonical(backtest(market)).full != canonical(baseline).full:
        raise NotRepeatable(
            "two runs on the same market gave different records, so perturbed runs cannot be "
            "compared; fix the random seed or remove state kept between runs"
        )
    results = run_probes(
        backtest, market, baseline, r=r, seed=seed, sweep=sweep
    ) + check_invariants(baseline, market, costs)
    return Certificate(results, overall(results), seed, r), baseline


def certify(
    backtest: Backtest,
    market: Market,
    *,
    r: int = 32,
    seed: int = 0,
    costs: CostModel | None = None,
    sweep: int | None = None,
) -> Certificate:
    """Certify one backtest on one market with r samples per probe from ``Random(seed)``.

    ``sweep`` limits how many bars F-sweep tests (None: every bar; 0: off), for a backtest
    too slow to run about twice per bar.

    ``costs`` is the fee schedule the backtest should have paid. Without it, L2-fees checks
    only that itemised fees add up.
    """
    return certify_run(backtest, market, r=r, seed=seed, costs=costs, sweep=sweep)[0]
