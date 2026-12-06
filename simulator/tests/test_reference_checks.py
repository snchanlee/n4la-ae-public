"""Reject incomplete or corrupted design grids without running the simulator."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulator.reference_checks import ROOT, verify  # noqa: E402


class ReferenceChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.csv = self.output / "data/raw/results.csv"
        self.csv.parent.mkdir(parents=True)
        with (ROOT / "reference/results.csv").open(newline="") as source:
            self.rows = [
                row
                for row in csv.DictReader(source)
                if row["model"] in ("Qwen3-8B", "Nemotron-Nano-9B")
                and row["batch"] in ("1", "16")
                and row["hbm_gbs"] == "6553.6"
            ]
        self.assertEqual(len(self.rows), 48)

    def write_rows(self, rows):
        with self.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def test_complete_grid_emits_comparison_receipt(self):
        self.write_rows(self.rows)
        with contextlib.redirect_stdout(io.StringIO()):
            result = verify(self.output, 48)
        self.assertEqual(result["status"], "PASS")
        self.assertGreater(result["numeric_fields_checked"], 0)
        receipt = self.output / "validation/reference_comparison.json"
        self.assertEqual(json.loads(receipt.read_text()), result)

    def test_duplicate_and_missing_design_points_are_rejected(self):
        for rows in (self.rows[:-1], self.rows[:-1] + [self.rows[0]]):
            with self.subTest(rows=len(rows)):
                self.write_rows(rows)
                with self.assertRaises(AssertionError):
                    verify(self.output, 48)

    def test_numeric_corruption_and_nonfinite_values_are_rejected(self):
        for value in ("0", "nan", "inf"):
            with self.subTest(value=value):
                rows = [dict(row) for row in self.rows]
                rows[0]["tps"] = value
                self.write_rows(rows)
                with self.assertRaises(AssertionError):
                    verify(self.output, 48)


if __name__ == "__main__":
    unittest.main()
