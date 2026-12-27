"""Dated NSE cash-market equity delivery statutory and exchange fee schedule.

Each row covers a date range; together they run from 2010-01-01 onward with no gaps or
overlaps (docs/plan.md section 12.3). Primary regulatory and exchange references include:
- STT: Finance Act 2006 s.76; Finance Act 2012; NSE/FATAX/20990, 23500, 27711, 32385,
  63809, 73524; STT Rules 2004 Rules 3 and 4.
- NSE transaction charges (first-slab retail pass-through before 1 Oct 2024, flat thereafter):
  NSE/FA/46730, NSE/FA/56129, NSE/FA/61137, NSE/FA/64232, NSE/FA/73061.
- NSE IPFT: NSE/FA/56129, NSE/FA/73061.
- SEBI turnover fee: SEBI PR 49/2014; LAD-NRO/GN/2014-15/03/1089; SEBI/LAD/NRO/GN/2016-17/037
  (NSE/FA/34501); SEBI/L.A.D.-N.R.O./G.N./2019/03 (NSE/FA/40632); SEBI/LAD-NRO/GN/2020/011
  (NSE/FA/44514).
- Stamp duty: Maharashtra Stamp Act 1958 Sch I Art 51A(b)(i) (pre-Jul-2020 proxy); Indian
  Stamp Act 1899 as amended by Finance Act 2019 and NCL/CMPT/43115 (from 1 Jul 2020).
- Indirect tax (service tax and GST): Notifications 8/2009-ST, 14/2015-ST, 21/2015-ST,
  22/2015-ST; Finance Act 2012; Finance Act 2016 Ch VI; CGST/IGST 11/2017-CT(R) and
  8/2017-IT(R); Notification 04/2022-Central Tax (Rate) (NSE/FATAX/52993).

Known gaps (docs/methodology.md section 8):
- From 1 Aug 2020 to 31 Mar 2023 NSE charged Rs 275 per crore, not 325 or 345, on EQ-series
  stocks outside the NIFTY 50 and NIFTY Next 50 (NSE/FA/46225, 47844, 49796, 50832, 51855,
  53913). A trade here carries no index membership, so the standard rate is used for all.
- Taxing the exchange charge but not the SEBI fee before July 2017 is a convention: the
  sources disagree on both.
- The start date of the Rs 0.01 per crore IPFT rate is not sourced; NSE/FA/56129 only calls
  it "existing" in March 2023.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal

RateUnit = Literal["percent", "rs_per_crore"]
ChargeSide = Literal["buy", "sell", "both"]
RoundingMode = Literal["paisa_half_up", "rupee_half_up", "rupee_ceil"]


@dataclass(frozen=True, slots=True)
class RateRow:
    """Single dated rate entry in the NSE equity delivery charge schedule."""

    component: str
    effective_from: date
    effective_to: date | None
    rate: Decimal
    unit: RateUnit
    side: ChargeSide
    base: str
    source_id: str
    rounding: RoundingMode = "paisa_half_up"


COMPONENTS: tuple[str, ...] = (
    "stt_delivery",
    "nse_txn",
    "nse_ipft",
    "sebi_turnover_fee",
    "stamp_duty_delivery",
    "indirect_tax",
)

_COMPONENT_ALIASES: dict[str, str] = {
    "stt": "stt_delivery",
    "exchange": "nse_txn",
    "ipft": "nse_ipft",
    "sebi": "sebi_turnover_fee",
    "stamp": "stamp_duty_delivery",
    "gst": "indirect_tax",
}

RATE_SCHEDULE: tuple[RateRow, ...] = (
    # Securities Transaction Tax, delivery
    RateRow(
        component="stt_delivery",
        effective_from=date(2006, 6, 1),
        effective_to=date(2012, 6, 30),
        rate=Decimal("0.125"),
        unit="percent",
        side="both",
        base="stt_value",
        source_id=(
            "Finance Act 2006 s.76; NSE/FATAX/20990 (12 Jun 2012) "
            "col C 'effective rate till 30.06.2012'"
        ),
        rounding="rupee_half_up",
    ),
    RateRow(
        component="stt_delivery",
        effective_from=date(2012, 7, 1),
        effective_to=None,
        rate=Decimal("0.1"),
        unit="percent",
        side="both",
        base="stt_value",
        source_id=(
            "Finance Act 2012; NSE/FATAX/20990; "
            "reconfirmed NSE/FATAX/23500, 27711, 32385, 63809, 73524"
        ),
        rounding="rupee_half_up",
    ),
    # NSE transaction charge (top slab retail pass-through before 2024-10-01, flat thereafter)
    RateRow(
        component="nse_txn",
        effective_from=date(2009, 10, 1),
        effective_to=date(2020, 12, 31),
        rate=Decimal("325.0"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id=(
            "NSE/FA/46730 'existing' column; 2009 start: "
            "NSE circular of 7 Sep 2009 via Business Standard/Moneylife"
        ),
        rounding="paisa_half_up",
    ),
    RateRow(
        component="nse_txn",
        effective_from=date(2021, 1, 1),
        effective_to=date(2023, 3, 31),
        rate=Decimal("345.0"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id="NSE/FA/46730 (18 Dec 2020)",
        rounding="paisa_half_up",
    ),
    RateRow(
        component="nse_txn",
        effective_from=date(2023, 4, 1),
        effective_to=date(2024, 3, 31),
        rate=Decimal("325.0"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id="NSE/FA/56129 (24 Mar 2023)",
        rounding="paisa_half_up",
    ),
    RateRow(
        component="nse_txn",
        effective_from=date(2024, 4, 1),
        effective_to=date(2024, 9, 30),
        rate=Decimal("322.0"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id="NSE/FA/61137 (14 Mar 2024)",
        rounding="paisa_half_up",
    ),
    RateRow(
        component="nse_txn",
        effective_from=date(2024, 10, 1),
        effective_to=date(2026, 2, 28),
        rate=Decimal("297.0"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id="NSE/FA/64232 (27 Sep 2024); cited as 'NSE/FA/64323' in NSE/FA/73061",
        rounding="paisa_half_up",
    ),
    RateRow(
        component="nse_txn",
        effective_from=date(2026, 3, 1),
        effective_to=None,
        rate=Decimal("306.99"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id="NSE/FA/73061 (27 Feb 2026)",
        rounding="paisa_half_up",
    ),
    # NSE Investor Protection Fund Trust (IPFT) contribution
    RateRow(
        component="nse_ipft",
        effective_from=date(2009, 10, 1),
        effective_to=date(2023, 3, 31),
        rate=Decimal("0.01"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id="NSE/FA/56129 ('from existing Rs.0.01 per crore')",
        rounding="paisa_half_up",
    ),
    RateRow(
        component="nse_ipft",
        effective_from=date(2023, 4, 1),
        effective_to=date(2026, 2, 28),
        rate=Decimal("10.0"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id="NSE/FA/56129; confirmed as 'existing' in NSE/FA/73061",
        rounding="paisa_half_up",
    ),
    RateRow(
        component="nse_ipft",
        effective_from=date(2026, 3, 1),
        effective_to=None,
        rate=Decimal("0.01"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id="NSE/FA/73061",
        rounding="paisa_half_up",
    ),
    # SEBI turnover fee
    RateRow(
        component="sebi_turnover_fee",
        effective_from=date(2009, 10, 1),
        effective_to=date(2014, 5, 22),
        rate=Decimal("10.0"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id="SEBI PR 49/2014 ('enhanced from Rs. 10 to Rs. 20')",
        rounding="paisa_half_up",
    ),
    RateRow(
        component="sebi_turnover_fee",
        effective_from=date(2014, 5, 23),
        effective_to=date(2017, 3, 31),
        rate=Decimal("20.0"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id=(
            "SEBI (Payment of Fees) (Amendment) Regulations 2014, "
            "No. LAD-NRO/GN/2014-15/03/1089 (in force on publication, 23 May 2014)"
        ),
        rounding="paisa_half_up",
    ),
    RateRow(
        component="sebi_turnover_fee",
        effective_from=date(2017, 4, 1),
        effective_to=date(2019, 3, 31),
        rate=Decimal("15.0"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id=(
            "SEBI/LAD/NRO/GN/2016-17/037 (6 Mar 2017; fee table w.e.f. 1 Apr 2017); NSE/FA/34501"
        ),
        rounding="paisa_half_up",
    ),
    RateRow(
        component="sebi_turnover_fee",
        effective_from=date(2019, 4, 1),
        effective_to=date(2020, 5, 31),
        rate=Decimal("10.0"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id="SEBI/L.A.D.-N.R.O./G.N./2019/03 (22 Mar 2019); NSE/FA/40632 (2 Apr 2019)",
        rounding="paisa_half_up",
    ),
    RateRow(
        component="sebi_turnover_fee",
        effective_from=date(2020, 6, 1),
        effective_to=date(2021, 3, 31),
        rate=Decimal("5.0"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id=(
            "SEBI PR 24/2020 (27 Apr 2020); SEBI/LAD-NRO/GN/2020/011 (8 May 2020); NSE/FA/44514"
        ),
        rounding="paisa_half_up",
    ),
    RateRow(
        component="sebi_turnover_fee",
        effective_from=date(2021, 4, 1),
        effective_to=None,
        rate=Decimal("10.0"),
        unit="rs_per_crore",
        side="both",
        base="trade_value",
        source_id="Sunset in SEBI/LAD-NRO/GN/2020/011; NSE levies page (updated 17 Apr 2026)",
        rounding="paisa_half_up",
    ),
    # Stamp duty, delivery (Maharashtra proxy before 2020-07-01, unified buyer-only thereafter)
    RateRow(
        component="stamp_duty_delivery",
        effective_from=date(2009, 10, 1),
        effective_to=date(2020, 6, 30),
        rate=Decimal("0.01"),
        unit="percent",
        side="both",
        base="trade_value",
        source_id=(
            "Maharashtra Stamp Act 1958, Sch I Art 51A(b)(i) "
            "'One rupee for every rupees 10,000 or part thereof' "
            "(inserted Mah. 32 of 2005 w.e.f. 7 May 2005)"
        ),
        rounding="rupee_ceil",
    ),
    RateRow(
        component="stamp_duty_delivery",
        effective_from=date(2020, 7, 1),
        effective_to=None,
        rate=Decimal("0.015"),
        unit="percent",
        side="buy",
        base="trade_value",
        source_id=(
            "Indian Stamp Act 1899 as amended by Finance Act 2019 (Part I Ch IV); "
            "NSE stamp-duty page; NCL/CMPT/43115 (3 Jan 2020) methodology; "
            "S.O. 1226(E) 30 Mar 2020 and PIB PRID 1635399"
        ),
        rounding="rupee_half_up",
    ),
    # Indirect tax on broker and exchange services (service tax before 2017-07-01, GST thereafter)
    RateRow(
        component="indirect_tax",
        effective_from=date(2009, 2, 24),
        effective_to=date(2012, 3, 31),
        rate=Decimal("10.3"),
        unit="percent",
        side="both",
        base="brokerage+nse_txn",
        source_id=(
            "Service tax 10% + 2% EC + 1% SHEC; Notification 8/2009-ST; "
            "TRU letter D.O.F. 334/1/2012-TRU"
        ),
        rounding="paisa_half_up",
    ),
    RateRow(
        component="indirect_tax",
        effective_from=date(2012, 4, 1),
        effective_to=date(2015, 5, 31),
        rate=Decimal("12.36"),
        unit="percent",
        side="both",
        base="brokerage+nse_txn",
        source_id="Finance Act 2012 (12% + cesses); TRU D.O.F. 334/5/2015-TRU para 3.1",
        rounding="paisa_half_up",
    ),
    RateRow(
        component="indirect_tax",
        effective_from=date(2015, 6, 1),
        effective_to=date(2015, 11, 14),
        rate=Decimal("14.0"),
        unit="percent",
        side="both",
        base="brokerage+nse_txn",
        source_id="Notification 14/2015-ST (19 May 2015)",
        rounding="paisa_half_up",
    ),
    RateRow(
        component="indirect_tax",
        effective_from=date(2015, 11, 15),
        effective_to=date(2016, 5, 31),
        rate=Decimal("14.5"),
        unit="percent",
        side="both",
        base="brokerage+nse_txn",
        source_id="Swachh Bharat Cess 0.5%: Notifications 21/2015-ST and 22/2015-ST (6 Nov 2015)",
        rounding="paisa_half_up",
    ),
    RateRow(
        component="indirect_tax",
        effective_from=date(2016, 6, 1),
        effective_to=date(2017, 6, 30),
        rate=Decimal("15.0"),
        unit="percent",
        side="both",
        base="brokerage+nse_txn",
        source_id=("Krishi Kalyan Cess 0.5%, Finance Act 2016 Ch VI (TRU D.O.F. 334/8/2016-TRU)"),
        rounding="paisa_half_up",
    ),
    RateRow(
        component="indirect_tax",
        effective_from=date(2017, 7, 1),
        effective_to=date(2022, 7, 17),
        rate=Decimal("18.0"),
        unit="percent",
        side="both",
        base="brokerage+nse_txn+nse_ipft",
        source_id=(
            "CGST/IGST rate notifications 11/2017-CT(R) and 8/2017-IT(R), "
            "heading 9971; NSE levies page"
        ),
        rounding="paisa_half_up",
    ),
    RateRow(
        component="indirect_tax",
        effective_from=date(2022, 7, 18),
        effective_to=None,
        rate=Decimal("18.0"),
        unit="percent",
        side="both",
        base="brokerage+nse_txn+nse_ipft+sebi_turnover_fee",
        source_id=(
            "Notification 04/2022-Central Tax (Rate) (13 Jul 2022); NSE/FATAX/52993 (18 Jul 2022)"
        ),
        rounding="paisa_half_up",
    ),
)

_BY_COMPONENT: dict[str, tuple[RateRow, ...]] = {
    comp: tuple(row for row in RATE_SCHEDULE if row.component == comp) for comp in COMPONENTS
}


def rows_for(component: str) -> tuple[RateRow, ...]:
    """Return all dated RateRows for a component in chronological order.

    Accepts canonical TOML component names (e.g. 'sebi_turnover_fee') and short FeeLine
    aliases (e.g. 'sebi'). Raises LookupError for unknown components.
    """
    canonical = _COMPONENT_ALIASES.get(component, component)
    rows = _BY_COMPONENT.get(canonical)
    if rows is None:
        raise LookupError(f"unknown cost component: {component!r}")
    return rows


def rate_in_force(component: str, day: date) -> RateRow:
    """Return the RateRow in force for component on day (inclusive bounds).

    Accepts canonical TOML component names and short FeeLine aliases.
    Raises LookupError if component is unknown or day is outside schedule coverage.
    """
    for row in rows_for(component):
        if row.effective_from <= day and (row.effective_to is None or day <= row.effective_to):
            return row
    raise LookupError(f"no rate in force for {component!r} on {day.isoformat()}")
