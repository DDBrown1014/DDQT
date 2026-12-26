"""Date, accession and restatement checks on public SEC file examples.

Offline. These are deliberately narrow data audits. No market signals,
no assumption that the reported acceptance time was the public release.
"""

import argparse
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
import json
import re

from sec_samples import paths

LIMIT = date(2024, 12, 31)
SALES = "RevenueFromContractWithCustomerExcludingAssessedTax"
COST = "CostOfGoodsAndServicesSold"


@dataclass(frozen=True)
class Annual:
    cik: int
    accession: str
    period: date
    filed: date
    accepted: datetime

    def __post_init__(self):
        if not re.fullmatch(r"[0-9]{10}-[0-9]{2}-[0-9]{6}", self.accession):
            raise ValueError("Invalid accession")
        if not 0 < self.cik < 10**10 or self.period > min(self.filed, self.accepted.date()):
            raise ValueError("Inconsistent issuer or dates")
        if max(self.filed, self.accepted.date()) > LIMIT:
            raise ValueError("Outside audit period")


def parse_header(text):
    """These two flattened text copies have a single issuer in the header."""
    def one(key, pattern):
        matches = re.findall(re.escape(key) + r"[ \t]*(" + pattern + r")[ \t]*$",
                             text[:3000], flags=re.MULTILINE)
        if len(matches) != 1:
            raise ValueError(f"Ambiguous or missing header {key}")
        return matches[0]

    if one("CONFORMED SUBMISSION TYPE:", r"[^\s]+") != "10-K":
        raise ValueError("Not an original 10-K")
    return Annual(
        int(one("CENTRAL INDEX KEY:", r"[0-9]+")),
        one("ACCESSION NUMBER:", r"[0-9-]+"),
        date.fromisoformat(one("CONFORMED PERIOD OF REPORT:", r"[0-9]{8}")),
        date.fromisoformat(one("FILED AS OF DATE:", r"[0-9]{8}")),
        datetime.strptime(one("ACCEPTANCE-DATETIME>", r"[0-9]{14}"), "%Y%m%d%H%M%S"),
    )


def submission_at(submissions, period):
    """Read only the recent page. Absence cannot rule out older filings."""
    page = submissions["filings"]["recent"]
    keys = ("form", "reportDate", "filingDate", "accessionNumber", "acceptanceDateTime")
    original = []
    for form, end, filed, accession, accepted in zip(*(page[k] for k in keys), strict=True):
        if form == "10-K" and end == period.isoformat() and date.fromisoformat(filed) <= LIMIT:
            if "T" not in accepted:
                raise ValueError("Missing acceptance time")
            original.append(Annual(int(submissions["cik"]), accession, period,
                                   date.fromisoformat(filed), datetime.fromisoformat(accepted)))
    if len(original) != 1:
        raise ValueError("Missing or ambiguous annual report on recent page")
    return original[0]


def usd(document, tag):
    return document["facts"].get("us-gaap", {}).get(tag, {}).get("units", {}).get("USD", [])


def read_fact(document, header, tag, *, stock=False):
    """Choose only the current period shown by that filing, never max(fy)."""
    if int(document["cik"]) != header.cik:
        raise ValueError("Issuer mismatch")
    values = set()
    for row in usd(document, tag):
        if row["accn"] != header.accession:
            continue
        if row["form"] != "10-K" or row["filed"] != header.filed.isoformat() or row.get("fp") != "FY":
            raise ValueError("Metadata mismatch within accession")
        if row["end"] != header.period.isoformat():
            continue
        start = row.get("start")
        if stock:
            if start is not None:
                continue
        else:
            if not start or not 350 <= (header.period - date.fromisoformat(start)).days + 1 <= 380:
                continue
        value = Decimal(str(row["val"]))
        if not value.is_finite():
            raise ValueError("Invalid value")
        values.add((start, value))
    if len(values) != 1:
        raise ValueError(f"Missing or conflicting annual {tag}")
    return next(iter(values))


def gross_check(document, header):
    gross, revenue, cost = (read_fact(document, header, tag) for tag in ("GrossProfit", SALES, COST))
    _, assets = read_fact(document, header, "Assets", stock=True)
    if len({gross[0], revenue[0], cost[0]}) != 1 or assets <= 0:
        raise ValueError("Inconsistent periods or missing denominator")
    if revenue[1] - cost[1] != gross[1]:
        raise ValueError("Check tax, revenue scope or cost categories")
    return gross[1], revenue[1], round(100 * gross[1] / assets, 4)


def filing_history(document, start, end):
    """Track this one USD annual period, including later comparative disclosures."""
    seen = {}
    for row in usd(document, "NetIncomeLoss"):
        if (row.get("start"), row["end"]) != (start, end) or row["form"] not in ("10-K", "10-K/A"):
            continue
        filing = date.fromisoformat(row["filed"])
        if filing > LIMIT:
            continue
        key = (filing, row["form"], row["accn"])
        value = Decimal(str(row["val"]))
        if not value.is_finite() or seen.setdefault(key, value) != value:
            raise ValueError("Conflicting net income")
    return sorted((day, form, acc, v) for (day, form, acc), v in seen.items())


def audit(directory):
    fixture = paths(directory)

    def load(name):
        return json.loads(fixture[name].read_text(encoding="utf-8"), parse_float=Decimal)

    apple_text = fixture["apple_report"].read_text(encoding="utf-8")
    header = parse_header(apple_text)
    apple = load("apple")
    gross, sales, ratio = gross_check(apple, header)
    for label, amount in (("Total gross margin", gross), ("Total net sales", sales)):
        amounts = re.findall(label + r"\s+([0-9,]+)", apple_text)
        if amount not in [Decimal(s.replace(",", "")) * 1_000_000 for s in amounts]:
            raise ValueError(f"Check printed millions for {label}")

    ies = load("ies")
    ies_header = parse_header(fixture["ies_report"].read_text(encoding="utf-8"))
    read_fact(ies, ies_header, "NetIncomeLoss")
    hist = filing_history(ies, "2010-10-01", "2011-09-30")
    if [v[1] for v in hist[:2]] != ["10-K", "10-K/A"] or hist[0][0] >= hist[1][0]:
        raise ValueError("Recheck filing order")

    snow = load("snow")
    periods = {r["end"] for r in usd(snow, "GrossProfit")
               if r["accn"] == "0001640147-24-000101" and r["fy"] == 2024 and r["form"] == "10-K"}
    tesla = load("submission")
    example = submission_at(tesla, date(2021, 12, 31))
    return {
        "aapl": {
            "accepted_as_printed": header.accepted.isoformat(),
            "filed": header.filed.isoformat(),
            "period": header.period.isoformat(),
            "annual_gp_ends_in_accession": sorted({
                r["end"] for r in usd(apple, "GrossProfit") if r["accn"] == header.accession
            }),
            "sales_and_gross_reconciled_to_text_millions": True,
            "gp_to_assets_pct": str(ratio),
        },
        "ies": {
            "matched_year": ies_header.period.year,
            "fiscal_2011_disclosure_dates": [r[0].isoformat() for r in hist],
            "first_amendment_change_usd": str(hist[1][3] - hist[0][3]),
            "later_comparisons_equal_first_amendment": [r[3] == hist[1][3] for r in hist[2:]],
        },
        "snow_gp_ends_same_fy_and_accession": sorted(periods),
        "ma_has_us_gaap_gross_profit_tag": "GrossProfit" in load("mastercard")["facts"]["us-gaap"],
        "lpa_namespaces": sorted(load("ifrs")["facts"]),
        "tsla": {
            "date_gap_as_printed": (example.filed - example.accepted.date()).days,
            "more_archives_listed": len(tesla["filings"]["files"]),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    print(json.dumps(audit(parser.parse_args().directory), indent=2))
