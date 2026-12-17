"""Tests for the dated NSE equity delivery statutory and exchange rate schedule."""

from __future__ import annotations

import itertools
from datetime import date, timedelta
from decimal import Decimal

import pytest

from btforensics.costs import IndiaDelivery, RateRow, rate_in_force
from btforensics.costs.schedule import COMPONENTS, RATE_SCHEDULE, rows_for


def test_schedule_has_no_gaps_or_overlaps_2010_to_2026() -> None:
    """Every component has contiguous, non-overlapping coverage from 2010-01-01 to 2026-12-31."""
    start = date(2010, 1, 1)
    end = date(2026, 12, 31)

    for component in COMPONENTS:
        rows = rows_for(component)
        assert len(rows) > 0
        assert rows[0].effective_from <= start
        assert rows[-1].effective_to is None

        for row in rows:
            assert row.component == component
            assert row.source_id.strip() != ""
            if row.effective_to is not None:
                assert row.effective_from <= row.effective_to

        for prev, curr in itertools.pairwise(rows):
            assert prev.effective_to is not None
            assert prev.effective_to + timedelta(days=1) == curr.effective_from

        day = start
        while day <= end:
            matches = [
                row
                for row in rows
                if row.effective_from <= day
                and (row.effective_to is None or day <= row.effective_to)
            ]
            assert len(matches) == 1, f"{component} has {len(matches)} matches on {day}"
            assert rate_in_force(component, day) == matches[0]
            day += timedelta(days=1)


def test_sebi_fee_halved_jun2020_to_mar2021() -> None:
    """SEBI turnover fee was halved to Rs 5/crore from 2020-06-01 to 2021-03-31 (NSE/FA/44514)."""
    before = rate_in_force("sebi_turnover_fee", date(2020, 5, 31))
    first_day = rate_in_force("sebi_turnover_fee", date(2020, 6, 1))
    mid = rate_in_force("sebi", date(2020, 10, 15))
    last_day = rate_in_force("sebi_turnover_fee", date(2021, 3, 31))
    after = rate_in_force("sebi_turnover_fee", date(2021, 4, 1))

    assert before.rate == Decimal("10.0")
    assert first_day.rate == Decimal("5.0")
    assert mid == first_day
    assert last_day == first_day
    assert after.rate == Decimal("10.0")
    assert "SEBI/LAD-NRO/GN/2020/011" in first_day.source_id

    model = IndiaDelivery()
    sebi_before = {
        line.name: line.amount for line in model.fees(date(2020, 5, 31), "buy", 100_000.0)
    }["sebi"]
    sebi_during = {
        line.name: line.amount for line in model.fees(date(2020, 7, 15), "buy", 100_000.0)
    }["sebi"]
    sebi_after = {
        line.name: line.amount for line in model.fees(date(2021, 4, 1), "buy", 100_000.0)
    }["sebi"]
    assert sebi_before == Decimal("0.10")
    assert sebi_during == Decimal("0.05")
    assert sebi_after == Decimal("0.10")


def test_key_statutory_and_exchange_transitions() -> None:
    """Verify boundary dates across STT, NSE txn, IPFT, SEBI, stamp duty, and indirect tax."""
    # STT: 0.125% -> 0.1% on 2012-07-01
    assert rate_in_force("stt", date(2012, 6, 30)).rate == Decimal("0.125")
    assert rate_in_force("stt", date(2012, 7, 1)).rate == Decimal("0.1")

    # NSE transaction charge (top slab before 2024-10-01, flat thereafter)
    assert rate_in_force("exchange", date(2020, 12, 31)).rate == Decimal("325.0")
    assert rate_in_force("exchange", date(2021, 1, 1)).rate == Decimal("345.0")
    assert rate_in_force("exchange", date(2023, 3, 31)).rate == Decimal("345.0")
    assert rate_in_force("exchange", date(2023, 4, 1)).rate == Decimal("325.0")
    assert rate_in_force("exchange", date(2024, 3, 31)).rate == Decimal("325.0")
    assert rate_in_force("exchange", date(2024, 4, 1)).rate == Decimal("322.0")
    assert rate_in_force("exchange", date(2024, 9, 30)).rate == Decimal("322.0")
    assert rate_in_force("exchange", date(2024, 10, 1)).rate == Decimal("297.0")
    assert rate_in_force("exchange", date(2026, 2, 28)).rate == Decimal("297.0")
    assert rate_in_force("exchange", date(2026, 3, 1)).rate == Decimal("306.99")

    # IPFT: 0.01 -> 10.0 -> 0.01
    assert rate_in_force("ipft", date(2023, 3, 31)).rate == Decimal("0.01")
    assert rate_in_force("ipft", date(2023, 4, 1)).rate == Decimal("10.0")
    assert rate_in_force("ipft", date(2026, 2, 28)).rate == Decimal("10.0")
    assert rate_in_force("ipft", date(2026, 3, 1)).rate == Decimal("0.01")

    # SEBI turnover fee earlier changes
    assert rate_in_force("sebi", date(2014, 5, 22)).rate == Decimal("10.0")
    assert rate_in_force("sebi", date(2014, 5, 23)).rate == Decimal("20.0")
    assert rate_in_force("sebi", date(2017, 3, 31)).rate == Decimal("20.0")
    assert rate_in_force("sebi", date(2017, 4, 1)).rate == Decimal("15.0")
    assert rate_in_force("sebi", date(2019, 3, 31)).rate == Decimal("15.0")
    assert rate_in_force("sebi", date(2019, 4, 1)).rate == Decimal("10.0")

    # Stamp duty: 0.01% both sides (Maharashtra proxy) -> 0.015% buy only on 2020-07-01
    stamp_old = rate_in_force("stamp", date(2020, 6, 30))
    stamp_new = rate_in_force("stamp", date(2020, 7, 1))
    assert (stamp_old.rate, stamp_old.side) == (Decimal("0.01"), "both")
    assert (stamp_new.rate, stamp_new.side) == (Decimal("0.015"), "buy")

    # Service tax and GST rates and bases
    assert rate_in_force("gst", date(2012, 3, 31)).rate == Decimal("10.3")
    assert rate_in_force("gst", date(2012, 4, 1)).rate == Decimal("12.36")
    assert rate_in_force("gst", date(2015, 6, 1)).rate == Decimal("14.0")
    assert rate_in_force("gst", date(2015, 11, 15)).rate == Decimal("14.5")
    assert rate_in_force("gst", date(2016, 6, 1)).rate == Decimal("15.0")
    assert rate_in_force("gst", date(2017, 6, 30)).base == "brokerage+nse_txn"

    gst_pre_sebi = rate_in_force("gst", date(2017, 7, 1))
    gst_last_pre_sebi = rate_in_force("gst", date(2022, 7, 17))
    gst_with_sebi = rate_in_force("gst", date(2022, 7, 18))
    assert gst_pre_sebi.rate == Decimal("18.0")
    assert gst_pre_sebi.base == "brokerage+nse_txn+nse_ipft"
    assert gst_last_pre_sebi == gst_pre_sebi
    assert gst_with_sebi.rate == Decimal("18.0")
    assert gst_with_sebi.base == "brokerage+nse_txn+nse_ipft+sebi_turnover_fee"


def test_rate_in_force_raises_lookup_error_outside_coverage() -> None:
    """LookupError is raised for unknown components and dates prior to schedule start."""
    with pytest.raises(LookupError):
        rate_in_force("unknown_component", date(2025, 3, 15))

    with pytest.raises(LookupError):
        rate_in_force("stt_delivery", date(2006, 5, 31))

    with pytest.raises(LookupError):
        rate_in_force("nse_txn", date(2009, 9, 30))

    with pytest.raises(LookupError):
        rows_for("nonexistent")


def test_rate_schedule_rows_are_immutable_rate_rows() -> None:
    """All schedule entries are frozen RateRow instances using Decimal rates."""
    assert len(RATE_SCHEDULE) == 26
    for row in RATE_SCHEDULE:
        assert isinstance(row, RateRow)
        assert isinstance(row.rate, Decimal)
