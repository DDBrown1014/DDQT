"""Audit dates and available US-GAAP fields in three frozen SEC sample ZIPs.

Local files only. Output counts, never the filings or a portfolio. Use this to
audit these fixtures, not as a point-in-time database or a production importer.
"""

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile


FILES = {
    "2009q3.zip": "dca07de82a7c40d28108cd3ba4fbce4225a9c5bd2bd9deea7167ff4992c8ddfa",
    "2010q1.zip": "2a4db2340ab1662d5135d7e17be1a58352c5959017350f0ef2174135f9996125",
    "2010q2.zip": "25f416b020fd3e62a67dbf8c6522c9f239e716099b61cf5d05a59a91ffdef1f1",
}
# A field's presence does not establish its economic meaning or coverage.
REVENUE = ("Revenues", "SalesRevenueNet", "RevenueFromContractWithCustomerExcludingAssessedTax")
COST = ("CostOfGoodsSold", "CostOfGoodsAndServicesSold", "CostOfRevenue")
BS = ("Assets", "StockholdersEquity")
IS = REVENUE + COST + (
    "GrossProfit", "InterestExpense", "SellingGeneralAndAdministrativeExpense", "ExciseAndSalesTaxes"
)
TAGS = {tag: ("BS", "0") for tag in BS} | {tag: ("IS", "4") for tag in IS}


def rows(archive, member, required):
    """Read without extracting. A changed schema needs a new audit."""
    if archive.namelist().count(member) != 1:
        raise ValueError("Missing or duplicate ZIP member")
    with archive.open(member) as binary, io.TextIOWrapper(binary, encoding="utf-8-sig") as stream:
        data = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if not data.fieldnames or set(required.split()) - set(data.fieldnames):
            raise ValueError(f"Missing {member} columns")
        if len(set(data.fieldnames)) != len(data.fieldnames):
            raise ValueError(f"Duplicate {member} column")
        for row in data:
            if None in row or None in row.values():
                raise ValueError(f"Malformed {member} row")
            yield row


def date_ymd(s):
    if len(s) != 8 or not s.isascii() or not s.isdigit():
        raise ValueError("Expected YYYYMMDD")
    return datetime.strptime(s, "%Y%m%d").date()


def identify(submissions):
    """A cross-sectional inventory, not a rule for live exclusion.

    Do not filter on prevrpt. It can reflect an amendment that was unknown
    at the original filing date. Ambiguous issuer-period keys are an error
    in this fixed sample. No accession is selected from future records.
    """
    counts = Counter()
    chosen = {}
    keys = set()
    accessions = set()
    for row in submissions:
        counts["submissions"] += 1
        accession = row["adsh"]
        if not accession.strip() or accession in accessions:
            raise ValueError("Missing or repeated accession")
        accessions.add(accession)
        if row["form"] == "10-K/A":
            counts["amendments_10k"] += 1
        if row["form"] != "10-K":
            continue
        counts["ordinary_10k"] += 1
        filed = date_ymd(row["filed"])
        accepted = datetime.fromisoformat(row["accepted"])
        if " " not in row["accepted"] or accepted.tzinfo is not None:
            raise ValueError("Unexpected time format in quarterly archive")
        # Keep the printed dates. No assumption about timezone or market close.
        gap = (filed - accepted.date()).days
        counts[f"filed_minus_accepted_days_{gap}"] += 1
        if gap != 0:
            counts["different_dates"] += 1
        if row["fp"] != "FY":
            counts["excluded_no_FY"] += 1
            continue
        if row["nciks"] != "1":
            counts["excluded_multi_issuer_after_FY"] += 1
            continue
        period = date_ymd(row["period"])
        if not row["cik"].isdigit() or period > filed or period > accepted.date():
            raise ValueError("Inconsistent issuer or dates")
        key = (int(row["cik"]), period)
        if key in keys:
            raise ValueError("Several original 10-K filings for one issuer-period")
        keys.add(key)
        if row["fy"] and row["fy"] != row["period"][:4]:
            counts["fiscal_label_differs_from_period_year"] += 1
        if row["prevrpt"] == "1":
            counts["later_amended_not_filtered"] += 1
        chosen[accession] = row["period"]
    counts["single_issuer_FY"] = len(chosen)
    return chosen, counts, keys


def collect(chosen, presentation, numbers):
    # Match the face of the correct statement, including taxonomy version.
    presented = set()
    for row in presentation:
        tag = row["tag"]
        if (row["adsh"] in chosen and tag in TAGS and row["stmt"] == TAGS[tag][0]
                and row["inpth"] == "0" and row["version"].startswith("us-gaap/")):
            presented.add((row["adsh"], tag, row["version"]))
    counts = Counter()
    candidates = defaultdict(set)
    for row in numbers:
        counts["numeric_rows"] += 1
        acc, tag = row["adsh"], row["tag"]
        if (acc, tag, row["version"]) not in presented:
            continue
        if row["uom"] != "USD" or row["segments"] or row["coreg"]:
            continue
        if row["qtrs"] != TAGS[tag][1] or not row["value"]:
            continue
        if row["ddate"] != chosen[acc]:
            counts["other_period_rows_skipped"] += 1
            continue
        value = Decimal(row["value"])
        if not value.is_finite():
            raise ValueError("Non-finite statement value")
        candidates[acc, tag].add((row["version"], value))

    by_accession = {acc: {} for acc in chosen}
    for (acc, tag), values in candidates.items():
        if len(values) != 1:
            counts["conflicting_accession_tags"] += 1
            continue
        by_accession[acc][tag] = next(iter(values))[1]
        counts["field_" + tag] += 1
    return by_accession, counts


def combinations(reports):
    """Count fields present together, without substituting aliases or zeros."""
    counts = Counter()
    counts["unique_revenue_and_cost"] = 0
    counts["gross_profit_and_assets"] = 0
    counts["rough_five_field_overlap"] = 0
    for values in reports.values():
        rev = [values[k] for k in REVENUE if k in values]
        cost = [values[k] for k in COST if k in values]
        gp = values.get("GrossProfit")
        assets = values.get("Assets")
        if gp is not None and assets is not None and assets > 0:
            counts["gross_profit_and_assets"] += 1
        if len(rev) > 1 or len(cost) > 1:
            counts["several_revenue_or_cost_tags"] += 1
        if len(rev) != 1 or len(cost) != 1:
            continue
        counts["unique_revenue_and_cost"] += 1
        if assets is not None and assets > 0:
            counts["unique_revenue_and_cost_and_assets"] += 1
        if gp is not None:
            counts["gross_profit_crosscheck"] += 1
            if gp == rev[0] - cost[0]:
                counts["gross_profit_equal"] += 1
            else:
                counts["gross_profit_different"] += 1
                # Post-hoc reconciliation only. Do not rewrite the published number.
                if rev[0] - cost[0] - gp == values.get("ExciseAndSalesTaxes"):
                    counts["difference_matches_excise_and_sales_taxes"] += 1
        if {"SellingGeneralAndAdministrativeExpense", "InterestExpense",
                "StockholdersEquity"} <= values.keys():
            # StockholdersEquity alone is not the required book equity.
            counts["rough_five_field_overlap"] += 1
    return counts


def audit(archive):
    sub = rows(archive, "sub.txt", "adsh cik form period fy fp filed accepted prevrpt nciks")
    pre = rows(archive, "pre.txt", "adsh stmt tag version inpth")
    num = rows(archive, "num.txt", "adsh tag version ddate qtrs uom segments coreg value")
    chosen, counts, keys = identify(sub)
    reports, item_counts = collect(chosen, pre, num)
    counts.update(item_counts)
    counts.update(combinations(reports))
    return counts, keys


def verify(directory):
    total = Counter()
    all_keys = set()
    result = {}
    for name, expected in FILES.items():
        path = directory / name
        with path.open("rb") as data:
            if hashlib.file_digest(data, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected version of {name}")
            data.seek(0)
            with ZipFile(data) as archive:
                counts, keys = audit(archive)
        if keys & all_keys:
            raise ValueError("Repeated issuer-period across archives")
        all_keys.update(keys)
        result[name] = dict(counts)
        total.update(counts)
    result["all_three"] = dict(total)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Local directory containing the three sample ZIPs")
    print(json.dumps(verify(parser.parse_args().directory), sort_keys=True, indent=2))
