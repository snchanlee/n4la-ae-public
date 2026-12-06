"""Check Figure 8 arithmetic and Figure 10 aggregation."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from figure10 import summarize  # noqa: E402
from reproduce_hardware import BASELINE, TARGET, figure8, load_ppa  # noqa: E402


class PaperHardwareTests(unittest.TestCase):
    def test_figure8_all_variants_and_headline_rounding(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            output = Path(directory)
            rows = figure8(output)
            receipt = json.loads((output / "figure8_checks.json").read_text())
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0]["design"], BASELINE)
        self.assertEqual(rows[0]["normalized_tops_per_mm2"], 1)
        self.assertEqual(rows[0]["normalized_tops_per_w"], 1)
        self.assertEqual(receipt["matched_printed_precision"], 12)
        self.assertEqual(receipt["peak_tops_per_core"], 1.024)

    def test_figure8_preserves_receipt_and_fails_on_mismatched_inputs(self):
        ppa = load_ppa()
        area, power = ppa[TARGET]
        ppa[TARGET] = (area * 2, power)
        with (
            tempfile.TemporaryDirectory() as directory,
            contextlib.redirect_stdout(io.StringIO()),
            patch("reproduce_hardware.load_ppa", return_value=ppa),
        ):
            output = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "Figure 8 checks differ"):
                figure8(output)
            receipt = json.loads((output / "figure8_checks.json").read_text())
            self.assertLess(receipt["matched_printed_precision"], len(receipt["checks"]))

    def test_figure10_uses_geometric_mean_for_throughput(self):
        rows = []
        for model, speedup in (("model-a", 1.44), ("model-b", 1)):
            for design in (BASELINE, "Dense-SA", TARGET):
                for mode in ("iso_tp", "iso_area"):
                    for phase in ("prefill", "decode"):
                        for batch in (1, 16, 256):
                            rows.append(
                                {
                                    "model": model,
                                    "design": design,
                                    "mode": mode,
                                    "phase": phase,
                                    "batch": batch,
                                    "tps": speedup if design == TARGET else 1,
                                    "energy_per_token_mj": 0.75
                                    if design == TARGET
                                    else 1,
                                }
                            )
        checks = summarize(rows)
        self.assertEqual(len(checks), 13)
        self.assertAlmostEqual(checks[0]["recalculated"], 25)
        self.assertAlmostEqual(checks[6]["recalculated"], 20)


if __name__ == "__main__":
    unittest.main()
