"""Transaction cost models for NSE cash-market equity delivery trades.

Rounding follows the statutory and broker contract-note rules documented in the schedule:
- STT: nearest rupee, half-up (STT Rules 2004 Rule 4; NSE/FATAX/20990, NSE/FATAX/73524).
- Stamp duty: ceiling to the rupee under the pre-Jul-2020 Maharashtra proxy
  (Maharashtra Stamp Act 1958 Sch I Art 51A(b)(i), 'or part thereof'); nearest rupee,
  half-up from 1 Jul 2020 (NCL/CMPT/43115 Annexure 1 para 2).
- Brokerage, NSE transaction charge, IPFT, SEBI fee: half-up to the paisa (Rs 0.01),
  each line separately (NSE/FA/46730, NSE/FA/56129, NSE/FA/61137, NSE/FA/64232,
  NSE/FA/73061, SEBI/LAD-NRO/GN/2020/011).
- Indirect tax (service tax / GST): half-up to the paisa on the sum of already-rounded
  base lines (CGST/IGST 11/2017-CT(R); Notification 04/2022-Central Tax (Rate),
  NSE/FATAX/52993).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from typing import Literal, Protocol, runtime_checkable

from btforensics.costs.schedule import RateRow, RoundingMode, rate_in_force

TradeSide = Literal["buy", "sell"]

_ZERO = Decimal("0.00")
_PAISA = Decimal("0.01")
_NOISE = Decimal("0.0001")
_RUPEE = Decimal("1")
_HUNDRED = Decimal("100")
_TEN_THOUSAND = Decimal("10000")
_CRORE = Decimal("10000000")


def _round_paisa(value: Decimal) -> Decimal:
    """Round a Decimal amount half-up to the paisa (2 decimal places)."""
    rounded = value.quantize(_PAISA, rounding=ROUND_HALF_UP)
    return _ZERO if rounded == 0 else rounded


def _round_rupee(value: Decimal, rounding: str = ROUND_HALF_UP) -> Decimal:
    """Round a Decimal amount to the rupee using ``rounding``, formatted to paisa scale."""
    rounded = value.quantize(_RUPEE, rounding=rounding).quantize(_PAISA)
    return _ZERO if rounded == 0 else rounded


def _round_charge(value: Decimal, mode: RoundingMode) -> Decimal:
    """Round a Decimal charge according to a RateRow's statutory rounding mode."""
    if mode == "paisa_half_up":
        return _round_paisa(value)
    if mode == "rupee_ceil":
        return _round_rupee(value, ROUND_CEILING)
    return _round_rupee(value, ROUND_HALF_UP)


def _to_notional_decimal(notional: float) -> Decimal:
    """Validate a float notional and round off the noise of its float multiplication.

    ``qty * price`` can land a hair off the true amount (3,125 x Rs 18.40 comes out as
    57499.99999999999), and a rounding rule that jumps at that amount turns the hair into a
    rupee. A hundredth of a paisa is far below any price step and far above the noise.
    """
    if not math.isfinite(notional) or notional < 0.0:
        raise ValueError(f"notional must be finite and non-negative, got {notional!r}")
    return _ZERO if notional == 0.0 else Decimal(str(notional)).quantize(_NOISE)


def _validate_side(side: TradeSide) -> None:
    """Validate that trade side is 'buy' or 'sell'."""
    if side not in ("buy", "sell"):
        raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")


def _raw_charge(value: Decimal, row: RateRow, side: TradeSide) -> Decimal:
    """Compute unrounded charge for a single scheduled RateRow."""
    if row.side != "both" and row.side != side:
        return _ZERO
    divisor = _HUNDRED if row.unit == "percent" else _CRORE
    return value * row.rate / divisor


@dataclass(frozen=True, slots=True)
class FeeLine:
    """Single itemized fee line on a contract note.

    Valid names are: brokerage, stt, exchange, ipft, sebi, stamp, gst.
    """

    name: str
    amount: Decimal


@runtime_checkable
class CostModel(Protocol):
    """Protocol for computing itemized trade fees on a given trading day."""

    def fees(self, day: date, side: TradeSide, notional: float) -> tuple[FeeLine, ...]: ...


@dataclass(frozen=True, slots=True)
class IndiaDelivery:
    """Dated NSE cash-market equity delivery statutory and brokerage cost model.

    Always returns all seven FeeLines in exact order:
    brokerage, stt, exchange, ipft, sebi, stamp, gst.

    Rates and tax bases are looked up by trade date from the dated NSE/SEBI/CBIC schedule
    (including NSE/FATAX/20990, NSE/FA/46730, NSE/FA/56129, NSE/FA/61137, NSE/FA/64232,
    NSE/FA/73061, NSE/FA/44514, NCL/CMPT/43115, NSE/FATAX/52993).
    """

    brokerage_per_order: Decimal = Decimal("0")

    def __post_init__(self) -> None:
        if not self.brokerage_per_order.is_finite() or self.brokerage_per_order < 0:
            raise ValueError(
                "brokerage_per_order must be finite and non-negative, "
                f"got {self.brokerage_per_order!r}"
            )

    def fees(self, day: date, side: TradeSide, notional: float) -> tuple[FeeLine, ...]:
        """Compute all seven itemized delivery charges for one leg."""
        _validate_side(side)
        value = _to_notional_decimal(notional)

        stt_row = rate_in_force("stt_delivery", day)
        txn_row = rate_in_force("nse_txn", day)
        ipft_row = rate_in_force("nse_ipft", day)
        sebi_row = rate_in_force("sebi_turnover_fee", day)
        stamp_row = rate_in_force("stamp_duty_delivery", day)
        tax_row = rate_in_force("indirect_tax", day)

        brokerage = _round_paisa(self.brokerage_per_order)
        stt = _round_charge(_raw_charge(value, stt_row, side), stt_row.rounding)
        exchange = _round_charge(_raw_charge(value, txn_row, side), txn_row.rounding)
        ipft = _round_charge(_raw_charge(value, ipft_row, side), ipft_row.rounding)
        sebi = _round_charge(_raw_charge(value, sebi_row, side), sebi_row.rounding)
        stamp = _round_charge(_raw_charge(value, stamp_row, side), stamp_row.rounding)

        rounded_by_component: dict[str, Decimal] = {
            "brokerage": brokerage,
            "nse_txn": exchange,
            "nse_ipft": ipft,
            "sebi_turnover_fee": sebi,
        }
        tax_base = _ZERO
        for part in tax_row.base.split("+"):
            tax_base += rounded_by_component[part]
        gst = _round_charge(tax_base * tax_row.rate / _HUNDRED, tax_row.rounding)

        return (
            FeeLine("brokerage", brokerage),
            FeeLine("stt", stt),
            FeeLine("exchange", exchange),
            FeeLine("ipft", ipft),
            FeeLine("sebi", sebi),
            FeeLine("stamp", stamp),
            FeeLine("gst", gst),
        )


@dataclass(frozen=True, slots=True)
class BrokerageOnly:
    """Naive cost model charging only a flat per-order brokerage and omitting statutory fees."""

    brokerage_per_order: Decimal

    def __post_init__(self) -> None:
        if not self.brokerage_per_order.is_finite() or self.brokerage_per_order < 0:
            raise ValueError(
                "brokerage_per_order must be finite and non-negative, "
                f"got {self.brokerage_per_order!r}"
            )

    def fees(self, day: date, side: TradeSide, notional: float) -> tuple[FeeLine, ...]:
        """Return only the brokerage FeeLine (or an empty tuple if brokerage rate is zero)."""
        _validate_side(side)
        _to_notional_decimal(notional)
        if self.brokerage_per_order == 0:
            return ()
        return (FeeLine("brokerage", _round_paisa(self.brokerage_per_order)),)


@dataclass(frozen=True, slots=True)
class FlatBps:
    """Simple proportional cost model charging a flat basis-point rate on trade notional."""

    bps: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.bps) or self.bps < 0.0:
            raise ValueError(f"bps must be finite and non-negative, got {self.bps!r}")

    def fees(self, day: date, side: TradeSide, notional: float) -> tuple[FeeLine, ...]:
        """Return a single brokerage FeeLine for bps on notional (or empty tuple if bps is 0)."""
        _validate_side(side)
        value = _to_notional_decimal(notional)
        if self.bps == 0.0:
            return ()
        amount = _round_paisa(value * Decimal(str(self.bps)) / _TEN_THOUSAND)
        return (FeeLine("brokerage", amount),)
