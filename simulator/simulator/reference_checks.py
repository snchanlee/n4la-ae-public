"""Compare generated design points with the archived reference table.

This module reads reference outputs only after simulation has completed.
"""

import csv
import json
import math
from pathlib import Path

if not __debug__:
    raise RuntimeError(
        "Reference validation requires assertions: run without Python optimization."
    )

ROOT = Path(__file__).resolve().parents[1]
KEY = ("model", "design", "mode", "phase", "batch", "hbm_gbs")


def verify(output, expected_rows):
    def load(path):
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        indexed = {tuple(row[k] for k in KEY): row for row in rows}
        assert len(indexed) == len(rows), f"Duplicate design points: {path}"
        return indexed

    reference = load(ROOT / "reference/results.csv")
    generated = load(output / "data/raw/results.csv")
    assert len(generated) == expected_rows, (len(generated), expected_rows)
    assert generated.keys() <= reference.keys()
    if expected_rows == 5400:
        assert generated.keys() == reference.keys(), "Incomplete full design grid"
    else:
        expected = {
            (model, design, mode, phase, str(batch), "6553.6")
            for model in ("Qwen3-8B", "Nemotron-Nano-9B")
            for design in ("Dense-Mul", "Dense-SA", "N4LA-1:4")
            for mode in ("iso_tp", "iso_area")
            for phase in ("prefill", "decode")
            for batch in (1, 16)
        }
        assert generated.keys() == expected, "Unexpected smoke design grid"
    ignored = {"scenario_sha256", "timing_policy_sha256"}
    max_relative_error = 0.0
    fields_checked = 0
    for key, row in generated.items():
        old = reference[key]
        assert row.keys() == old.keys(), (key, row.keys() ^ old.keys())
        for field, value in row.items():
            if field in ignored:
                continue
            try:
                x, y = float(value), float(old[field])
            except ValueError:
                assert value == old[field], (key, field, value, old[field])
                continue
            assert math.isfinite(x) and math.isfinite(y), (key, field)
            assert math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-7), (key, field, x, y)
            max_relative_error = max(
                max_relative_error, abs(x - y) / max(abs(y), 1e-30)
            )
            fields_checked += 1
    result = dict(
        status="PASS",
        rows=len(generated),
        numeric_fields_checked=fields_checked,
        relative_tolerance=1e-9,
        absolute_tolerance=1e-7,
        max_relative_error=max_relative_error,
        ignored_provenance_fields=sorted(ignored),
        scope="Fresh numerical outputs vs archived scenario, not a measured chip or exact paper parameter match.",
    )
    path = output / "validation/reference_comparison.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result
