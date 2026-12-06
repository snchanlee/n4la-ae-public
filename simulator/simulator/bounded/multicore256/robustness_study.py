"""All-model BW/DRAM-energy grid plus assumption and generation sensitivities.

Independent numerical workers and atomic physical-point checkpoints make this
restartable. Startup/common-engine and energy-only projections reuse unchanged
linear schedules; directly changing policy, area, routing or metadata re-runs
the capacity-checked mapper. No existing RTL or headline parameters are edited.
"""

from __future__ import annotations

import ast
import copy
import csv
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import run
from current_policy import FINGERPRINT, POLICY, ROOT
from export_roofline import CRITICAL as CRITICAL
from export_roofline import ENERGY as ENERGY
from export_roofline import key as key

CFG = json.loads((ROOT / "config/robustness_sensitivity.json").read_text())
CARD = json.loads((ROOT / "config/card256_manifest.json").read_text())
PROFILE = json.loads((ROOT / "config/roofline_final_profiles.json").read_text())
for field in (
    "attention_macs_per_second",
    "attention_softmax_scores_per_second",
    "attention_power_mw",
    "attention_leakage_mw",
):
    run.base.CONFIG[field] *= CARD["attention_engine_scale"]
BASE_CONFIG = copy.deepcopy(run.base.CONFIG)
BASE_DESIGNS = dict(run.base.DESIGNS)
ORIGINAL_ROUTING = run.base.expected_unique
ORIGINAL_COMMON = run.base.common_phase
PREP = {name: run.base.prep(name) for name in BASE_CONFIG["models"]}
DESIGNS = BASE_CONFIG["designs_full"]
SPEC_AST = ast.parse((ROOT / "bounded/multicore64/run.py").read_text())
FUNCTION = next(
    n for n in SPEC_AST.body if isinstance(n, ast.FunctionDef) and n.name == "run_one"
)
RETURN = next(
    n.value
    for n in ast.walk(FUNCTION)
    if isinstance(n, ast.Return)
    and isinstance(n.value, ast.Dict)
    and len(n.value.keys) > 20
)
FIELDS = {k.value for k in RETURN.keys}
CONFIG_HASH = hashlib.sha256(json.dumps(CFG, sort_keys=True).encode()).hexdigest()
STUDY_HASH = hashlib.sha256(
    (FINGERPRINT + CONFIG_HASH).encode() + Path(__file__).read_bytes()
).hexdigest()
CACHE = ROOT / "data/checkpoints" / ("robustness_" + STUDY_HASH)
STATUS = ROOT / "validation/robustness_status.json"
POINT = ("model", "mode", "phase", "batch", "in_len", "out_len", "hbm_gbs")


def numeric(v):
    if v == "":
        return v
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def slug(value):
    return str(value).replace(".", "p").replace("-", "_")


def canonical(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    return value


def normalize(spec):
    return json.dumps(canonical(spec), sort_keys=True, separators=(",", ":"))


def cache_path(spec):
    return CACHE / (hashlib.sha256(normalize(spec).encode()).hexdigest() + ".json")


def write_json(path, data):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, sort_keys=True) + "\n")
    os.replace(temp, path)


def read_csv(path):
    return list(csv.DictReader(path.open(newline="")))


def write_csv(path, rows):
    fields = list(dict.fromkeys(f for r in rows for f in r))
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def core_count(design, mode, knobs):
    if mode == "iso_tp":
        return 256
    factor = knobs.get("attention_area_scale", 1)
    if factor == 1:
        return CARD["sizes"][design]["cores"]
    return area_core_count(design, factor)


@lru_cache(maxsize=32)
def area_core_count(design, factor):
    common = CARD["l2"]["area_mm2"] + factor * CARD["attention_area_mm2"]
    cores = math.floor(
        (CARD["dense_mul_iso_area_budget_mm2"] - common)
        / (BASE_DESIGNS[design][0] + BASE_CONFIG["local_sram_area_mm2"])
    )
    while (
        cores > 0 and run.study.minimum_l2_bytes(cores)[1][design] > run.study.L2_BYTES
    ):
        cores -= 1
    assert cores > 0
    return cores


def physical_spec(task):
    knobs = task["knobs"]
    design = task["design"]
    policy = dict(POLICY)
    for field in (
        "linear_unhidden_fraction",
        "requests_per_core_cycle",
        "outstanding_per_core",
        "buffer_slots",
    ):
        if field in knobs:
            policy[field] = knobs[field]
    meta = (
        knobs.get("metadata_extra_bits", 0)
        if design in BASE_CONFIG["designs_sota"]
        else 0
    )
    if meta:
        policy["sensitivity_metadata_extra_bits"] = meta
    routing = (
        knobs.get("routing", "uniform") if PREP[task["model"]]["expert"] else "uniform"
    )
    return dict(
        model=task["model"],
        design=design,
        phase=task["phase"],
        batch=task["batch"],
        in_len=task["in_len"],
        out_len=task["out_len"],
        hbm_gbs=task["hbm_gbs"],
        cores=core_count(design, task["mode"], knobs),
        policy=policy,
        metadata_extra_bits=meta,
        routing=routing,
    )


def physical_args(spec):
    return (
        PREP[spec["model"]],
        spec["design"],
        spec["phase"],
        spec["batch"],
        spec["hbm_gbs"],
        CARD["l2"],
        spec["in_len"],
        spec["out_len"],
        spec["cores"],
        "overlap_full",
        spec["policy"],
    )


def set_physical(spec):
    run.base.CONFIG.clear()
    run.base.CONFIG.update(copy.deepcopy(BASE_CONFIG))
    run.base.DESIGNS.clear()
    run.base.DESIGNS.update(BASE_DESIGNS)
    design = spec["design"]
    extra = spec["metadata_extra_bits"]
    if extra:
        area, power, leak, weight, activation = BASE_DESIGNS[design]
        run.base.DESIGNS[design] = (
            area,
            power,
            leak,
            weight + extra,
            activation + extra,
        )
    routing = spec["routing"]
    if routing == "uniform":
        run.base.expected_unique = ORIGINAL_ROUTING
    elif routing == "max_spread":
        run.base.expected_unique = lambda experts, assignments: min(
            experts, assignments
        )
    else:
        fraction = 0.5 if routing == "pool_50pct" else 0.25
        run.base.expected_unique = lambda experts, assignments: ORIGINAL_ROUTING(
            max(1, math.ceil(experts * fraction)), assignments
        )
