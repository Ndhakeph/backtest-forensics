"""The certificate: five causal probes plus seven invariants, one verdict.

The certifier's only input is ``Backtest = Callable[[Market], RunRecord]``. It runs the
backtest once on the market as given (the baseline; an exception there propagates), then
perturbs data printing at or after each sampled instant and compares records (see
``probes``), and checks the baseline's ledger and metrics (see ``invariants``).

Overall verdict: FAIL if any item fails; PASS if every applicable item passes; else
NO-EVIDENCE. N/A items (no aux series, no corporate actions, leverage allowed) are skipped.
"""

from __future__ import annotations

from dataclasses import dataclass

from btforensics.data import Market
from btforensics.engine.record import Backtest
from btforensics.integrity.invariants import check_invariants
from btforensics.integrity.probes import ProbeResult, Verdict, run_probes

__all__ = ["Certificate", "ProbeResult", "Verdict", "certify", "overall"]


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


def certify(backtest: Backtest, market: Market, *, r: int = 32, seed: int = 0) -> Certificate:
    """Certify one backtest on one market with r samples per probe from ``Random(seed)``."""
    if r < 1:
        raise ValueError(f"r={r} must be at least 1")
    baseline = backtest(market)
    results = run_probes(backtest, market, baseline, r=r, seed=seed) + check_invariants(
        baseline, market
    )
    return Certificate(results, overall(results), seed, r)
