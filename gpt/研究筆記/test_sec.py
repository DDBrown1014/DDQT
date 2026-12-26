"""Synthetic statement tests. No network, user inputs or market data."""

from datetime import date, datetime
from decimal import Decimal
import io
from unittest import TestCase
from zipfile import ZipFile

from fsd_check import collect, combinations, identify, rows
from sec_examples import (
    Annual, COST, SALES, filing_history, gross_check, parse_header, read_fact, submission_at
)


def archive_row(**kwargs):
    return dict({"adsh": "a", "form": "10-K", "fp": "FY", "nciks": "1",
                 "filed": "20230206", "accepted": "2023-02-03 19:00:00.0", "cik": "1",
                 "fy": "2022", "period": "20221231", "prevrpt": "1"}, **kwargs)


class Quarterly(TestCase):
    def test_amendments_are_not_an_original_filter(self):
        result, count, keys = identify([
            archive_row(), archive_row(adsh="b", form="10-K/A"),
            archive_row(adsh="c", fp=""), archive_row(adsh="d", nciks="2"),
        ])
        self.assertEqual(result, {"a": "20221231"})
        self.assertEqual(count["ordinary_10k"], 3)
        self.assertEqual(count["single_issuer_FY"], 1)
        self.assertEqual(count["filed_minus_accepted_days_3"], 3)
        self.assertEqual(count["later_amended_not_filtered"], 1)
        self.assertEqual(len(keys), 1)

    def test_duplicates_and_time_errors(self):
        for second in [archive_row(), archive_row(adsh="b"), archive_row(adsh="b", period="20231231"),
                       archive_row(adsh="b", filed=""), archive_row(adsh="b", accepted="2023-02-03")]:
            with self.subTest(second=second), self.assertRaises(ValueError):
                identify([archive_row(), second])

    def test_numeric_context(self):
        base = dict(adsh="a", tag="GrossProfit", version="us-gaap/2009")
        pre = dict(base, stmt="IS", inpth="0")
        fact = dict(base, ddate="20221231", qtrs="4", segments="", coreg="", uom="USD", value="5")
        numbers = [fact, fact.copy()]
        for override in [dict(qtrs="1"), dict(ddate="20211231"), dict(segments="USA"), dict(coreg="p"),
                         dict(uom="EUR"), dict(version="us-gaap/2010"), dict(adsh="x")]:
            numbers.append(dict(fact, value="8", **override))
        results, diag = collect({"a": "20221231"}, [pre], numbers)
        self.assertEqual(results["a"], {"GrossProfit": Decimal(5)})
        self.assertEqual(diag["other_period_rows_skipped"], 1)
        for change in [dict(stmt="BS"), dict(inpth="1")]:
            self.assertFalse(collect({"a": "20221231"}, [dict(pre, **change)], [fact])[0]["a"])
        other = dict(fact, value="8")
        results, diag = collect({"a": "20221231"}, [pre], [fact, other])
        self.assertEqual(diag["conflicting_accession_tags"], 1)
        self.assertFalse(results["a"])

    def test_exceptions_to_gross_identity(self):
        fields = {"Revenues": 100, "CostOfRevenue": 60, "GrossProfit": 36, "Assets": 80,
                  "ExciseAndSalesTaxes": 4}
        counts = combinations({"a": fields, "b": dict(fields, SalesRevenueNet=97)})
        self.assertEqual(counts["unique_revenue_and_cost"], 1)
        self.assertEqual(counts["gross_profit_and_assets"], 2)
        self.assertEqual(counts["several_revenue_or_cost_tags"], 1)
        self.assertEqual(counts["difference_matches_excise_and_sales_taxes"], 1)
        self.assertEqual(counts["rough_five_field_overlap"], 0)

    def test_zip_schema(self):
        for payload in ["tag\n", "a\ta\n", "a\tb\n1\n", "a\tb\n1\t2\t3\n"]:
            memory = io.BytesIO()
            with ZipFile(memory, "w") as z:
                z.writestr("n", payload)
            with ZipFile(memory) as z, self.assertRaises(ValueError):
                list(rows(z, "n", "a"))


class Examples(TestCase):
    def setUp(self):
        self.header = Annual(1, "0000000001-23-000001", date(2022, 12, 31),
                             date(2023, 2, 6), datetime(2023, 2, 3, 19))
        self.meta = dict(accn=self.header.accession, form="10-K", filed="2023-02-06", fp="FY",
                         start="2022-01-01", end="2022-12-31", fy=2022)
        self.facts = {}
        self.document = {"cik": "0000000001", "facts": {"us-gaap": self.facts}}
        for tag, val in [("GrossProfit", 30), (SALES, 70), (COST, 40), ("Assets", 150)]:
            row = dict(self.meta, val=val)
            if tag == "Assets":
                del row["start"]
            self.facts[tag] = {"units": {"USD": [row]}}

    def test_same_fy_comparatives(self):
        self.facts["GrossProfit"]["units"]["USD"].extend([
            dict(self.meta, start="2021-01-01", end="2021-12-31", val=29),
            dict(self.meta, start="2022-10-01", val=19),
            dict(self.meta, form="10-K/A", accn="0000000001-23-000009", val=99),
        ])
        self.assertEqual(gross_check(self.document, self.header)[2], Decimal(20))
        self.facts["GrossProfit"]["units"]["USD"].pop(0)
        with self.assertRaises(ValueError):
            read_fact(self.document, self.header, "GrossProfit")

    def test_conflicting_and_missing(self):
        tag = self.facts["GrossProfit"]["units"]
        for entry in [dict(self.meta, val=31), dict(self.meta, val=30, start="2022-01-02"),
                      dict(self.meta, val=30, filed="2023-02-07"), dict(self.meta, val=30, form="10-Q")]:
            tag["USD"].append(entry)
            with self.assertRaises(ValueError):
                read_fact(self.document, self.header, "GrossProfit")
            tag["USD"].pop()
        tag["EUR"] = tag.pop("USD")
        with self.assertRaises(ValueError):
            gross_check(self.document, self.header)

    def test_mismatch_and_not_zero(self):
        for document in [dict(self.document, cik=2), {"cik": 1, "facts": {"ifrs-full": {}}}]:
            with self.assertRaises(ValueError):
                gross_check(document, self.header)
        self.facts["Assets"]["units"]["USD"][0]["val"] = 0
        with self.assertRaises(ValueError):
            gross_check(self.document, self.header)

    def test_distinguish_restatement(self):
        amendments = [dict(self.meta, val=0),
                      dict(self.meta, val=-5, filed="2023-03-01", form="10-K/A", accn="b"),
                      dict(self.meta, val=99, filed="2025-01-01", accn="c")]
        self.facts["NetIncomeLoss"] = {"units": {"USD": amendments[::-1]}}
        hist = filing_history(self.document, "2022-01-01", "2022-12-31")
        self.assertEqual([r[-1] for r in hist], [0, -5])

    def test_headers_and_recent_pages(self):
        text = ("ACCEPTANCE-DATETIME>20230203190000\nACCESSION NUMBER: 0000000001-23-000001\n"
                "CONFORMED SUBMISSION TYPE: 10-K\nCONFORMED PERIOD OF REPORT: 20221231\n"
                "CENTRAL INDEX KEY: 1\nFILED AS OF DATE: 20230206\n")
        self.assertEqual(parse_header(text), self.header)
        with self.assertRaises(ValueError):
            parse_header(text + "CENTRAL INDEX KEY: 2\n")
        with self.assertRaises(ValueError):
            parse_header(text.replace("10-K", "10-K/A"))
        page = dict(form=["10-K"], reportDate=["2022-12-31"], filingDate=["2023-02-06"],
                    accessionNumber=[self.header.accession], acceptanceDateTime=["2023-02-03T19:00:00"])
        document = {"cik": 1, "filings": {"recent": page}}
        self.assertEqual(submission_at(document, self.header.period), self.header)
        page["form"].append("10-K")
        with self.assertRaises(ValueError):
            submission_at(document, self.header.period)
