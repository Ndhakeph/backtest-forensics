"""Contract-note reconciliation and cost-model tests."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from btforensics.costs import (
    BrokerageOnly,
    CostModel,
    FeeLine,
    FlatBps,
    IndiaDelivery,
    RateRow,
    rate_in_force,
)

EXPECTED_ORDER = ("brokerage", "stt", "exchange", "ipft", "sebi", "stamp", "gst")


def _assert_contract_note(
    fees: tuple[FeeLine, ...],
    expected: dict[str, Decimal],
    expected_total: Decimal,
) -> None:
    assert tuple(line.name for line in fees) == EXPECTED_ORDER
    actual = {line.name: line.amount for line in fees}
    for name in EXPECTED_ORDER:
        assert actual[name] == expected[name], f"line {name}: {actual[name]} != {expected[name]}"
    total = sum((line.amount for line in fees), Decimal("0.00"))
    assert total == expected_total


def test_contract_note_2019() -> None:
    """Reconcile Friday 15 Mar 2019 Rs 1,00,000 buy/sell notes for Rs 0 and Rs 20 brokerage."""
    day = date(2019, 3, 15)
    notional = 100_000.0

    # Variant A: zero brokerage (buy and sell identical under pre-Jul-2020 Maharashtra stamp duty)
    zero_brk = IndiaDelivery()
    expected_zero = {
        "brokerage": Decimal("0.00"),
        "stt": Decimal("100.00"),
        "exchange": Decimal("3.25"),
        "ipft": Decimal("0.00"),
        "sebi": Decimal("0.15"),
        "stamp": Decimal("10.00"),
        "gst": Decimal("0.59"),
    }
    _assert_contract_note(zero_brk.fees(day, "buy", notional), expected_zero, Decimal("113.99"))
    _assert_contract_note(zero_brk.fees(day, "sell", notional), expected_zero, Decimal("113.99"))

    # Variant B: Rs 20 per order brokerage (GST 4.185 -> 4.19 tests half-up tie rounding)
    flat_brk = IndiaDelivery(brokerage_per_order=Decimal("20"))
    expected_20 = {
        "brokerage": Decimal("20.00"),
        "stt": Decimal("100.00"),
        "exchange": Decimal("3.25"),
        "ipft": Decimal("0.00"),
        "sebi": Decimal("0.15"),
        "stamp": Decimal("10.00"),
        "gst": Decimal("4.19"),
    }
    _assert_contract_note(flat_brk.fees(day, "buy", notional), expected_20, Decimal("137.59"))
    _assert_contract_note(flat_brk.fees(day, "sell", notional), expected_20, Decimal("137.59"))


def test_contract_note_2025() -> None:
    """Reconcile 15 Mar 2025 Rs 1,00,000 buy/sell notes for Rs 0 and Rs 20 brokerage."""
    day = date(2025, 3, 15)
    notional = 100_000.0

    zero_brk = IndiaDelivery(Decimal("0"))
    expected_zero_buy = {
        "brokerage": Decimal("0.00"),
        "stt": Decimal("100.00"),
        "exchange": Decimal("2.97"),
        "ipft": Decimal("0.10"),
        "sebi": Decimal("0.10"),
        "stamp": Decimal("15.00"),
        "gst": Decimal("0.57"),
    }
    expected_zero_sell = {**expected_zero_buy, "stamp": Decimal("0.00")}
    _assert_contract_note(
        zero_brk.fees(day, "buy", notional),
        expected_zero_buy,
        Decimal("118.74"),
    )
    _assert_contract_note(
        zero_brk.fees(day, "sell", notional),
        expected_zero_sell,
        Decimal("103.74"),
    )

    flat_brk = IndiaDelivery(Decimal("20"))
    expected_20_buy = {
        "brokerage": Decimal("20.00"),
        "stt": Decimal("100.00"),
        "exchange": Decimal("2.97"),
        "ipft": Decimal("0.10"),
        "sebi": Decimal("0.10"),
        "stamp": Decimal("15.00"),
        "gst": Decimal("4.17"),
    }
    expected_20_sell = {**expected_20_buy, "stamp": Decimal("0.00")}
    _assert_contract_note(
        flat_brk.fees(day, "buy", notional),
        expected_20_buy,
        Decimal("142.34"),
    )
    _assert_contract_note(
        flat_brk.fees(day, "sell", notional),
        expected_20_sell,
        Decimal("127.34"),
    )


def test_contract_note_2026() -> None:
    """Reconcile Tuesday 15 Dec 2026 Rs 1,00,000 buy/sell notes for Rs 0 and Rs 20 brokerage."""
    day = date(2026, 12, 15)
    notional = 100_000.0

    zero_brk = IndiaDelivery()
    expected_zero_buy = {
        "brokerage": Decimal("0.00"),
        "stt": Decimal("100.00"),
        "exchange": Decimal("3.07"),
        "ipft": Decimal("0.00"),
        "sebi": Decimal("0.10"),
        "stamp": Decimal("15.00"),
        "gst": Decimal("0.57"),
    }
    expected_zero_sell = {**expected_zero_buy, "stamp": Decimal("0.00")}
    _assert_contract_note(
        zero_brk.fees(day, "buy", notional),
        expected_zero_buy,
        Decimal("118.74"),
    )
    _assert_contract_note(
        zero_brk.fees(day, "sell", notional),
        expected_zero_sell,
        Decimal("103.74"),
    )

    flat_brk = IndiaDelivery(Decimal("20"))
    expected_20_buy = {
        "brokerage": Decimal("20.00"),
        "stt": Decimal("100.00"),
        "exchange": Decimal("3.07"),
        "ipft": Decimal("0.00"),
        "sebi": Decimal("0.10"),
        "stamp": Decimal("15.00"),
        "gst": Decimal("4.17"),
    }
    expected_20_sell = {**expected_20_buy, "stamp": Decimal("0.00")}
    _assert_contract_note(
        flat_brk.fees(day, "buy", notional),
        expected_20_buy,
        Decimal("142.34"),
    )
    _assert_contract_note(
        flat_brk.fees(day, "sell", notional),
        expected_20_sell,
        Decimal("127.34"),
    )


def test_service_tax_era_and_stt_0125() -> None:
    """Verify pre-GST service tax rates/bases and pre-Jul-2012 STT of 0.125%."""
    # 2011: STT 0.125%, service tax 10.3% on brokerage + nse_txn
    fees_2011 = IndiaDelivery(Decimal("20")).fees(date(2011, 6, 15), "buy", 100_000.0)
    expected_2011 = {
        "brokerage": Decimal("20.00"),
        "stt": Decimal("125.00"),
        "exchange": Decimal("3.25"),
        "ipft": Decimal("0.00"),
        "sebi": Decimal("0.10"),
        "stamp": Decimal("10.00"),
        "gst": Decimal("2.39"),
    }
    _assert_contract_note(fees_2011, expected_2011, Decimal("160.74"))

    # 2016: STT 0.1%, SEBI Rs 20/crore, service tax 15% on brokerage + nse_txn
    fees_2016 = IndiaDelivery().fees(date(2016, 10, 15), "sell", 100_000.0)
    expected_2016 = {
        "brokerage": Decimal("0.00"),
        "stt": Decimal("100.00"),
        "exchange": Decimal("3.25"),
        "ipft": Decimal("0.00"),
        "sebi": Decimal("0.20"),
        "stamp": Decimal("10.00"),
        "gst": Decimal("0.49"),
    }
    _assert_contract_note(fees_2016, expected_2016, Decimal("113.94"))


def test_half_up_nearest_rupee_rounding_for_stt_and_stamp() -> None:
    """STT and stamp duty round half-up (0.50 -> 1, 2.50 -> 3, 4.50 -> 5) to nearest rupee."""
    model = IndiaDelivery()

    def fee_map(day: date, side: str, notional: float) -> dict[str, Decimal]:
        assert side in ("buy", "sell")
        fees = model.fees(day, "buy" if side == "buy" else "sell", notional)
        return {line.name: line.amount for line in fees}

    # STT 0.1%: Rs 500 -> 0.50 -> 1.00; Rs 499 -> 0.499 -> 0.00; Rs 2,500 -> 2.50 -> 3.00
    assert fee_map(date(2025, 3, 15), "buy", 500.0)["stt"] == Decimal("1.00")
    assert fee_map(date(2025, 3, 15), "buy", 499.0)["stt"] == Decimal("0.00")
    assert fee_map(date(2025, 3, 15), "buy", 2_500.0)["stt"] == Decimal("3.00")

    # Stamp 0.015% buy: Rs 30,000 -> 4.50 -> 5.00 (banker's rounding would give 4)
    assert fee_map(date(2025, 3, 15), "buy", 30_000.0)["stamp"] == Decimal("5.00")

    # Stamp 0.01% pre-2020: Rs 5,000 -> 0.50 -> 1.00
    assert fee_map(date(2019, 3, 15), "sell", 5_000.0)["stamp"] == Decimal("1.00")


def test_brokerage_only_and_flat_bps_models() -> None:
    """BrokerageOnly and FlatBps omit zero-rate lines and satisfy CostModel."""
    day = date(2025, 3, 15)

    brk = BrokerageOnly(Decimal("20"))
    assert isinstance(brk, CostModel)
    assert brk.fees(day, "buy", 100_000.0) == (FeeLine("brokerage", Decimal("20.00")),)
    assert brk.fees(day, "sell", 0.0) == (FeeLine("brokerage", Decimal("20.00")),)
    assert BrokerageOnly(Decimal("0")).fees(day, "buy", 100_000.0) == ()

    bps = FlatBps(10.0)
    assert isinstance(bps, CostModel)
    assert bps.fees(day, "buy", 100_000.0) == (FeeLine("brokerage", Decimal("100.00")),)
    assert FlatBps(1.5).fees(day, "sell", 100.0) == (FeeLine("brokerage", Decimal("0.02")),)
    assert FlatBps(0.0).fees(day, "buy", 100_000.0) == ()
    assert isinstance(IndiaDelivery(), CostModel)


def test_validation_and_zero_notional_edge_cases() -> None:
    """Validate negative/non-finite inputs, invalid sides, zero notional, and public exports."""
    day = date(2025, 3, 15)

    # Zero (including -0.0) notional returns non-negative 0.00 lines
    zero_fees = IndiaDelivery().fees(day, "buy", -0.0)
    assert all(line.amount == Decimal("0.00") for line in zero_fees)
    assert all(not line.amount.is_signed() for line in zero_fees)

    with pytest.raises(ValueError):
        IndiaDelivery(Decimal("-1"))
    with pytest.raises(ValueError):
        IndiaDelivery(Decimal("NaN"))
    with pytest.raises(ValueError):
        BrokerageOnly(Decimal("-5"))
    with pytest.raises(ValueError):
        BrokerageOnly(Decimal("Infinity"))
    with pytest.raises(ValueError):
        FlatBps(-0.5)
    with pytest.raises(ValueError):
        FlatBps(float("nan"))
    with pytest.raises(ValueError):
        IndiaDelivery().fees(day, "buy", -100.0)
    with pytest.raises(ValueError):
        IndiaDelivery().fees(day, "buy", float("inf"))
    with pytest.raises(ValueError):
        IndiaDelivery().fees(day, "short", 100_000.0)  # type: ignore[arg-type]

    # Public exports sanity check
    assert callable(rate_in_force)
    assert isinstance(rate_in_force("stt", day), RateRow)
