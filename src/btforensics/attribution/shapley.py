"""Exact Shapley values and Harsanyi dividends over a 2^k factorial table.

Computes exact cooperative-game attribution over at most 6 factors using two independent
algorithms:

1. Direct averaging of marginal contributions over all ``k!`` permutations:
   Shapley, L. S. (1953). A Value for n-Person Games. In Contributions to the Theory of
   Games II, Annals of Mathematics Studies 28, pp. 307-317.
2. Equal splitting of Harsanyi dividends (Moebius inversion on the coalition lattice):
   Harsanyi, J. C. (1963). A Simplified Bargaining Model for the n-Person Cooperative
   Game. International Economic Review, 4(2):194-220.

The efficiency relation ``sum(phi) == v(all) - v(none)`` is an algebraic identity for any
valid game (telescoping of marginal contributions per permutation), whereas agreement
between the two independent Shapley computations is a real computational cross-check.
The resulting Shapley values are an allocation over the declared factor set, not causal
effects.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass

from btforensics.attribution.factorial import (
    AttributionError,
    FactorialTable,
    coalitions,
)

TOL = 1e-9


@dataclass(frozen=True, slots=True)
class Attribution:
    """Shapley and Harsanyi-dividend decomposition of a complete 2^k factorial table.

    Fields:
        factors: Factor names in deterministic bitmask order.
        v_none: Response at the empty coalition ``v(empty)``.
        v_all: Response at the grand coalition ``v(N)``.
        phi: Shapley value per factor, allocating ``v_all - v_none`` (Shapley 1953,
            Contributions to the Theory of Games II, Annals of Mathematics Studies 28,
            307-317).
        main_effects: Singleton Harsanyi dividends ``d({i}) = v({i}) - v(empty)``.
        pairwise: Pairwise Harsanyi dividends ``d({i, j})`` keyed by
            ``(factors[i], factors[j])`` with ``i < j``.
        higher_order_mass: Non-negative L1 mass ``sum(|d(S)| for |S| >= 3)`` of order 3
            and higher interactions.
        dividends: Complete Moebius / Harsanyi dividend map ``S -> d(S)`` in bitmask
            order (Harsanyi 1963, International Economic Review 4(2):194-220).

    The efficiency sum ``sum(phi.values()) == v_all - v_none`` is an algebraic identity;
    agreement between ``shapley_by_permutation`` and ``shapley_by_dividends`` to
    ``1e-9`` is the real cross-check. Values are an allocation over the declared factor
    set, not causal effects.
    """

    factors: tuple[str, ...]
    v_none: float
    v_all: float
    phi: Mapping[str, float]
    main_effects: Mapping[str, float]
    pairwise: Mapping[tuple[str, str], float]
    higher_order_mass: float
    dividends: Mapping[frozenset[str], float]


def _fmt_coalition(coalition: frozenset[str], factors: tuple[str, ...]) -> str:
    return "{" + ", ".join(name for name in factors if name in coalition) + "}"


def _validate_table(table: FactorialTable) -> dict[frozenset[str], float]:
    """Validate that all 2^k coalitions are present and finite, in bitmask order."""
    ordered = coalitions(table.factors)
    clean: dict[frozenset[str], float] = {}
    for s in ordered:
        if s not in table.values:
            label = _fmt_coalition(s, table.factors)
            raise AttributionError(f"missing response for coalition {label}")
        val = table.values[s]
        if val is None or not math.isfinite(val):
            label = _fmt_coalition(s, table.factors)
            raise AttributionError(f"invalid (non-finite) response {val!r} for coalition {label}")
        clean[s] = float(val)
    if len(table.values) != len(clean):
        extra = [k for k in table.values if k not in clean]
        raise AttributionError(f"unexpected coalitions in table: {extra!r}")
    return clean


def dividends(table: FactorialTable) -> dict[frozenset[str], float]:
    """Compute Harsanyi dividends (Moebius inversion) for every coalition.

    Implements Harsanyi (1963), International Economic Review 4(2):194-220:

        d(S) = sum_{T subseteq S} (-1)^(|S| - |T|) * v(T)

    Coalitions are returned in deterministic bitmask order over ``table.factors``.
    In particular, ``d(empty) = v(empty)``, ``d({i}) = v({i}) - v(empty)``, and
    ``sum_{S subseteq R} d(S) = v(R)`` for every coalition ``R``.

    Raises:
        AttributionError: If any coalition is missing, unexpected, ``None``, or
            non-finite (naming the invalid coalition).
    """
    values = _validate_table(table)
    ordered = coalitions(table.factors)
    k = len(table.factors)
    result: dict[frozenset[str], float] = {}
    for mask_s in range(1 << k):
        s = ordered[mask_s]
        terms: list[float] = []
        for mask_t in range(mask_s + 1):
            if (mask_t & mask_s) == mask_t:
                t = ordered[mask_t]
                sign = -1.0 if (len(s) - len(t)) % 2 else 1.0
                terms.append(sign * values[t])
        result[s] = math.fsum(terms)
    return result


def shapley_by_permutation(table: FactorialTable) -> dict[str, float]:
    """Compute Shapley values by averaging marginal contributions over all ``k!`` orders.

    Implements the permutation formula of Shapley (1953), Contributions to the Theory of
    Games II, Annals of Mathematics Studies 28, pp. 307-317:

        phi_i = (1 / k!) * sum_{pi in S_k} (v(P_i(pi) union {i}) - v(P_i(pi)))

    where ``P_i(pi)`` is the set of factors preceding ``i`` in permutation ``pi``.
    Returns a dict keyed by ``table.factors`` in factor order.

    Raises:
        AttributionError: If any coalition is missing, unexpected, ``None``, or
            non-finite (naming the invalid coalition).
    """
    values = _validate_table(table)
    factors = table.factors
    k = len(factors)
    if k == 0:
        return {}
    totals: dict[str, list[float]] = {name: [] for name in factors}
    n_perms = math.factorial(k)
    for order in itertools.permutations(factors):
        seen: frozenset[str] = frozenset()
        prev_val = values[seen]
        for name in order:
            seen = seen | frozenset((name,))
            curr_val = values[seen]
            totals[name].append(curr_val - prev_val)
            prev_val = curr_val
    return {name: math.fsum(totals[name]) / n_perms for name in factors}


def shapley_by_dividends(table: FactorialTable) -> dict[str, float]:
    """Compute Shapley values as equal splits of Harsanyi dividends.

    Implements the Harsanyi-dividend representation of the Shapley value from Harsanyi
    (1963), International Economic Review 4(2):194-220, and Shapley (1953),
    Contributions to the Theory of Games II, Annals of Mathematics Studies 28,
    pp. 307-317:

        phi_i = sum_{S subseteq N: i in S} d(S) / |S|

    Returns a dict keyed by ``table.factors`` in factor order.

    Raises:
        AttributionError: If any coalition is missing, unexpected, ``None``, or
            non-finite (naming the invalid coalition).
    """
    divs = dividends(table)
    return {
        name: math.fsum(d / len(s) for s, d in divs.items() if name in s) for name in table.factors
    }


def attribute(table: FactorialTable) -> Attribution:
    """Compute full Shapley and Harsanyi-dividend attribution with dual cross-check.

    Computes Shapley values twice: by permutation averaging (Shapley 1953, Contributions
    to the Theory of Games II, Annals of Mathematics Studies 28, 307-317) and by equal
    splitting of Harsanyi dividends (Harsanyi 1963, International Economic Review
    4(2):194-220).

    Verifies, with both tolerances scaled up for tables whose values exceed 1:
        1. Both Shapley computations agree to within ``TOL = 1e-9`` per factor (a real
           independent cross-check between two distinct algorithms).
        2. ``sum(phi.values()) == v(all) - v(none)`` to within ``TOL = 1e-9`` (an
           algebraic identity for any valid game, verified here for numerical hygiene).

    Returns an ``Attribution`` containing main effects (singleton dividends), pairwise
    dividends, higher-order interaction mass (``|S| >= 3``), Shapley values ``phi``,
    full dividends, and ``v_none`` / ``v_all``.

    Raises:
        AttributionError: If the table is incomplete or contains non-finite / ``None``
            values (naming the coalition), or if either numerical check exceeds ``1e-9``.
    """
    values = _validate_table(table)
    divs = dividends(table)
    phi_perm = shapley_by_permutation(table)
    phi_div = shapley_by_dividends(table)

    # Relative above 1, so a response in rupees is not failed for float cancellation.
    tol = TOL * max(1.0, *(abs(v) for v in values.values()))
    for name in table.factors:
        diff = abs(phi_perm[name] - phi_div[name])
        if diff > tol:
            raise AttributionError(
                f"Shapley cross-check failed for {name!r}: "
                f"permutation={phi_perm[name]!r} vs dividends={phi_div[name]!r} "
                f"(diff={diff!r} > {tol})"
            )

    v_none = values[frozenset()]
    v_all = values[frozenset(table.factors)]
    phi_sum = math.fsum(phi_perm.values())
    total_change = v_all - v_none
    if abs(phi_sum - total_change) > tol:
        raise AttributionError(
            f"Shapley efficiency identity failed: "
            f"sum(phi)={phi_sum!r} vs v(all)-v(none)={total_change!r}"
        )

    main_effects = {name: divs[frozenset((name,))] for name in table.factors}
    pairwise = {
        (table.factors[i], table.factors[j]): divs[frozenset((table.factors[i], table.factors[j]))]
        for i in range(len(table.factors))
        for j in range(i + 1, len(table.factors))
    }
    higher_order_mass = math.fsum(abs(d) for s, d in divs.items() if len(s) >= 3)

    return Attribution(
        factors=table.factors,
        v_none=v_none,
        v_all=v_all,
        phi=phi_perm,
        main_effects=main_effects,
        pairwise=pairwise,
        higher_order_mass=higher_order_mass,
        dividends=divs,
    )


__all__ = [
    "TOL",
    "Attribution",
    "attribute",
    "dividends",
    "shapley_by_dividends",
    "shapley_by_permutation",
]
