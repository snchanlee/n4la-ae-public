#!/usr/bin/env python3
"""256 8x8-core, capacity-minimal L2 and 32x shared FP8 attention study.

Analytical counterfactual only: common HBM, L2 and attention engine; serial
layer timing. No physical global-fabric or HBM-controller validation.
"""

from __future__ import annotations

import csv
import importlib.util
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "multicore64" / "run.py"
spec = importlib.util.spec_from_file_location("n4la_256_study", SOURCE)
if not spec or not spec.loader:
    raise RuntimeError(f"Cannot load {SOURCE}")
study = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = study
spec.loader.exec_module(study)
base = study.base
study.HERE = HERE
study.CORES = 256
study.L2_BYTES = 16 * 2**20
study.L2_BANKS = 128
study.ATTENTION_SCALE = 32


def sizing(l2: dict) -> tuple[float, dict]:
    local_area = base.CONFIG["local_sram_area_mm2"]
    attention_area = study.ATTENTION_SCALE * base.CONFIG["attention_area_mm2"]
    common_area = l2["area_mm2"] + attention_area
    budget = common_area + study.CORES * (base.DESIGNS["Dense-Mul"][0] + local_area)
    sizes = {}
    for design in base.CONFIG["designs_full"]:
        pe_area = base.DESIGNS[design][0]
        area_limit = math.floor((budget - common_area) / (pe_area + local_area))
        cores = area_limit
        while (
            cores > 0
            and study.minimum_l2_bytes(cores)[1][design] > l2["modeled_capacity_bytes"]
        ):
            cores -= 1
        if cores < 1:
            raise RuntimeError(f"No feasible cores for {design}")
        sizes[design] = {
            "cores": cores,
            "area_limited_cores": area_limit,
            "l2_capacity_limited": cores < area_limit,
            "tile_double_buffer_bytes": study.minimum_l2_bytes(cores)[1][design],
            "compute_area_mm2": cores * pe_area,
            "local_sram_area_mm2": cores * local_area,
            "l2_area_mm2": l2["area_mm2"],
            "attention_area_mm2": attention_area,
            "total_area_mm2": cores * (pe_area + local_area) + common_area,
        }
    assert sizes["Dense-Mul"]["cores"] == study.CORES
    return budget, sizes


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
