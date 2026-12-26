"""Check the counterexamples in 季檔反例.md against three local SEC sample ZIPs.

Only counts and arithmetic differences are printed. No download or market data.
"""

import argparse
from collections import Counter
from datetime import datetime, time
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from fsd_check import COST, FILES, REVENUE, TAGS, date_ymd, identify, rows


SIGN_CASE = "0000920148-10-000021"
COST_CASE = "0001193125-10-038391"
SGA = "SellingGeneralAndAdministrativeExpense"
PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesAndMinorityInterest"
EXTRA_IS = (
    "ResearchAndDevelopmentExpense", "CostOfServices", "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet", "OperatingIncomeLoss", "IncomeLossFromEquityMethodInvestments",
    "InvestmentIncomeNet", "OtherNonoperatingIncomeExpense", PRETAX,
)
FIELDS = TAGS | {tag: ("IS", "4") for tag in EXTRA_IS} | {
    "MinorityInterest": ("BS", "0"), "PreferredStockValue": ("BS", "0")
}


def facts(archive, periods):
    """Keep a unique statement line and value per tag in these fixed files."""
    lines = {}
    if SIGN_CASE in periods:
        # The subtotal is issuer-specific. It only checks the sign in this one filing.
        tags = rows(archive, "tag.txt", "tag version custom datatype iord")
        matches = [(t["custom"], t["datatype"], t["iord"]) for t in tags
                   if t["version"] == SIGN_CASE and t["tag"] == PRETAX]
        if matches != [("1", "monetary", "D")]:
            raise ValueError("Unverified custom pretax subtotal")
    for row in rows(archive, "pre.txt", "adsh stmt inpth tag version report line negating plabel"):
        acc, tag, version = row["adsh"], row["tag"], row["version"]
        if acc not in periods or tag not in FIELDS:
            continue
        if tag == PRETAX:
            if acc != SIGN_CASE or version != acc or row["plabel"] != "Earnings before income taxes":
                continue
        elif not version.startswith("us-gaap/"):
            continue
        if row["stmt"] != FIELDS[tag][0] or row["inpth"] != "0":
            continue
        key = acc, tag, version
        if key in lines:
            raise ValueError("Ambiguous presentation line")
        lines[key] = row

    values = {acc: {} for acc in periods}
    labels = {acc: {} for acc in periods}
    for row in rows(archive, "num.txt", "adsh tag version ddate qtrs uom segments coreg value"):
        acc, tag = row["adsh"], row["tag"]
        key = acc, tag, row["version"]
        if key not in lines or row["uom"] != "USD" or row["segments"] or row["coreg"]:
            continue
        if row["ddate"] != periods[acc] or row["qtrs"] != FIELDS[tag][1] or not row["value"]:
            continue
        value = Decimal(row["value"])
        if tag in values[acc] or not value.is_finite():
            raise ValueError("Ambiguous or invalid statement value")
        values[acc][tag] = value
        labels[acc][tag] = lines[key]
    return values, labels


def dates(submissions, chosen):
    ordinary = [s for s in submissions if s["form"] == "10-K"]
    selected = [s for s in ordinary if s["adsh"] in chosen]
    amendments = [(s["cik"], s["period"]) for s in submissions if s["form"] == "10-K/A"]
    flagged = {(s["cik"], s["period"]) for s in selected if s["prevrpt"] == "1"}
    result = {
        "amendments": len(amendments),
        "selected_prevrpt": len(flagged),
        "flagged_keys_with_amendment": len(flagged.intersection(amendments)),
    }
    for name, group in (("ordinary", ordinary), ("selected", selected)):
        gaps = Counter()
        late_same_day = zero_seconds = 0
        for row in group:
            accepted = datetime.fromisoformat(row["accepted"])
            gap = (date_ymd(row["filed"]) - accepted.date()).days
            gaps[gap] += 1
            late_same_day += gap == 0 and accepted.time() > time(17, 30)
            zero_seconds += accepted.second == accepted.microsecond == 0
        result[name] = {
            "n": len(group), "filed_minus_accepted_days": dict(gaps),
            "different_dates": len(group) - gaps[0], "same_day_after_1730": late_same_day,
            "accepted_zero_seconds": zero_seconds,
        }
    flags = Counter()
    for row in selected:
        period = row["period"]
        suffix = re.search(r"(\d{8})\.xml$", row["instance"])
        if not suffix:
            raise ValueError("Unexpected instance filename")
        stamp = suffix[1]  # A clue to investigate, never a substitute for an XBRL context.
        flags["fy_year_differs"] += bool(row["fy"]) and row["fy"] != period[:4]
        flags["fy_2009_period_2010"] += row["fy"] == "2009" and period[:4] == "2010"
        flags["filename_date_differs"] += stamp != period
        flags["filename_year_differs"] += stamp[:4] != period[:4]
        flags["filename_jan1_to_3_period_dec31"] += (
            period == "20091231" and stamp in {"20100101", "20100102", "20100103"}
        )
    result["selected_period_checks"] = dict(flags)
    return result


def inspect_fields(selected, values, labels):
    result = Counter()
    five = set()
    for acc, row in selected.items():
        v, lines = values[acc], labels[acc]
        if not re.fullmatch(r"\d{4}", row["sic"]):
            raise ValueError("Missing SIC group")
        group = "sic_6000_6999" if row["sic"].startswith("6") else "other_sic"
        result[group] += 1
        result["large_accelerated"] += row["afs"] == "1-LAF"
        rev, cost = v.keys() & REVENUE, v.keys() & COST
        if len(rev) != 1 or len(cost) != 1:
            continue
        r, c = next(iter(rev)), next(iter(cost))
        if v.get("GrossProfit") == v[r] - v[c]:
            result["gross_profit_equal"] += 1
            result["equal_with_negating_cost"] += lines[c]["negating"] == "1"
        if not {SGA, "InterestExpense", "StockholdersEquity"} <= v.keys():
            continue
        five.add(acc)
        result["five_" + group] += 1
        result["five_large_accelerated"] += row["afs"] == "1-LAF"
        result["five_negative_interest"] += v["InterestExpense"] < 0
        result["five_interest_label_net"] += bool(
            re.search(r"\bnet\b", lines["InterestExpense"]["plabel"], re.I)
        )
        result["five_separate_service_cost"] += "CostOfServices" in v
        rd = "ResearchAndDevelopmentExpense"
        result["five_positive_rd"] += rd in v and v[rd] > 0
        result["five_nonzero_minority"] += "MinorityInterest" in v and v["MinorityInterest"] != 0
        pref = "PreferredStockValue"
        result["five_positive_preferred"] += pref in v and v[pref] > 0
    if not {SIGN_CASE, COST_CASE} <= five:
        raise ValueError("Missing example in five-field subset")
    result["five_field_overlap"] = len(five)
    return dict(result)


def check_examples(values, labels):
    """Use the same income statement in each case. Reject unmatched subtotals."""
    def verify_lines(acc, expected):
        lines = labels[acc]
        reports = {lines[tag]["report"] for tag in expected}
        if len(reports) != 1 or any(int(lines[t]["line"]) != i for t, i in expected.items()):
            raise ValueError("Unexpected income statement layout")

    verify_lines(SIGN_CASE, {
        "OperatingIncomeLoss": 7, "InterestExpense": 9, "IncomeLossFromEquityMethodInvestments": 10,
        "InvestmentIncomeNet": 11, "OtherNonoperatingIncomeExpense": 12, PRETAX: 13,
    })
    a = values[SIGN_CASE]
    expense = a["InterestExpense"]
    before_interest = (a["OperatingIncomeLoss"] + a["IncomeLossFromEquityMethodInvestments"]
                       + a["InvestmentIncomeNet"] + a["OtherNonoperatingIncomeExpense"])
    if expense >= 0 or labels[SIGN_CASE]["InterestExpense"]["negating"] != "0":
        raise ValueError("Unexpected interest sign or presentation")
    if before_interest + expense != a[PRETAX]:
        raise ValueError("Signed interest fails to reconcile")

    verify_lines(COST_CASE, {
        "SalesRevenueGoodsNet": 4, "SalesRevenueServicesNet": 5, "SalesRevenueNet": 6,
        "CostOfGoodsSold": 8, "CostOfServices": 9, SGA: 10,
        "ResearchAndDevelopmentExpense": 11, "OperatingIncomeLoss": 13,
    })
    b = values[COST_CASE]
    if b["SalesRevenueNet"] != b["SalesRevenueGoodsNet"] + b["SalesRevenueServicesNet"]:
        raise ValueError("Sales do not reconcile")
    gap = b["SalesRevenueNet"] - b["CostOfGoodsSold"] - b[SGA] - b["OperatingIncomeLoss"]
    if gap != b["CostOfServices"] + b["ResearchAndDevelopmentExpense"]:
        raise ValueError("Omitted expenses do not reconcile")
    return {
        "pretax_excess_if_negative_interest_subtracted_usd": str(before_interest - expense - a[PRETAX]),
        "excess_over_operating_income_if_service_cost_and_rd_omitted_usd": str(gap),
    }


def audit(directory):
    submissions, selected, values, labels = [], {}, {}, {}
    for filename, digest in FILES.items():
        with (directory / filename).open("rb") as data:
            if hashlib.file_digest(data, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected version of {filename}")
            data.seek(0)
            with ZipFile(data) as archive:
                required = "adsh cik form period fy fp filed accepted prevrpt nciks instance sic afs"
                batch = list(rows(archive, "sub.txt", required))
                periods, _, _ = identify(batch)
                numbers, presentation = facts(archive, periods)
            submissions.extend(batch)
            selected.update({s["adsh"]: s for s in batch if s["adsh"] in periods})
            values.update(numbers)
            labels.update(presentation)
    # Also reject duplicate accessions or issuer-period pairs across ZIPs.
    identify(submissions)
    return {
        "dates": dates(submissions, selected),
        "fields": inspect_fields(selected, values, labels),
        "examples": check_examples(values, labels),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory holding the three SEC sample ZIPs")
    print(json.dumps(audit(parser.parse_args().directory), indent=2, sort_keys=True))
