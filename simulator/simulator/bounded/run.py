#!/usr/bin/env python3
"""Bounded, fixed-batch single-card serial-service study. No trace or serving queue."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))
from common_engine_contract import (
    decode_pairs,
    prefill_read_tokens,
)  # noqa: E402 -- preserved backend needs the path above

SYSTEM = HERE.parent
CONFIG = json.loads((HERE / "config.json").read_text())
FREQ = CONFIG["frequency_mhz"] * 1e6
CACTI = {
    r["component"]: r
    for r in csv.DictReader((SYSTEM / "inputs/memory/cacti_memory.csv").open())
    if r["profile"] == "nvfp4_bfp8_50k"
}
PPA = {
    r["variant"]: r
    for r in csv.DictReader(
        (SYSTEM / "inputs/hardware/final_ppa_5bucket_fraction.csv").open()
    )
}
STATE_SPECS = json.loads((SYSTEM / "inputs/hybrid_state_specs.json").read_text())
RTL_TIMING = json.loads((SYSTEM / "inputs/rtl_timing_calibration.json").read_text())


def drain_cycles(design: str) -> int:
    return RTL_TIMING[design]["drain_cycles"]


# Common legal-trace PT-PX measurements, see experiments/dense3a/dense3a_report.md.
# The main four variants are deliberately not mixed with the older, unmatched
# five-bucket duty-trace powers in final_ppa_5bucket_fraction.csv.
DESIGNS = {
    "Dense-Mul": (0.135385, 97.5, 0.5669, 4.5, 8.5),
    "Dense-SA": (0.137162, 87.6, 0.5271, 4.5, 8.5),
    "Dense-3A": (0.108148, 82.4, 0.4324, 4.5, 8.5),
    "N4LA-1:4": (0.076419, 44.4, 0.2829, 4.5, 8.5),
    "M2XFP": (
        float(PPA["M2XFP"]["area_mm2"]),
        float(PPA["M2XFP"]["dynamic_power_mw"]),
        0.8302,
        4.5,
        4.5,
    ),
    "NV-M2XFP": (
        float(PPA["NV-M2XFP"]["area_mm2"]),
        float(PPA["NV-M2XFP"]["dynamic_power_mw"]),
        0.892,
        4.5,
        4.5,
    ),
    "MSQ-A4": (
        float(PPA["MicroScopiQ-A4"]["area_mm2"]),
        float(PPA["MicroScopiQ-A4"]["dynamic_power_mw"]),
        0.7472,
        4.3125,
        4.25,
    ),
    "MSQ-A8": (
        float(PPA["MicroScopiQ-A8"]["area_mm2"]),
        float(PPA["MicroScopiQ-A8"]["dynamic_power_mw"]),
        1.210,
        4.3125,
        8.25,
    ),
}


def ceil(x: float) -> int:
    return math.ceil(x - 1e-12)


def prep(model: str) -> dict:
    inv = json.loads((SYSTEM / "inputs/model_metadata" / f"{model}.json").read_text())
    fixed = []
    expert = defaultdict(set)
    total_params = 0
    attn_layers = set()
    scan_layers = set()
    for x in inv["linears"]:
        n, k = x["n"], x["k"]
        total_params += n * k
        if x["category"] == "moe_routed_expert":
            expert[(x["layer"], x["module"], n, k)].add(x["expert"])
        else:
            fixed.append((n, k))
        if x["category"] == "attention_projection":
            attn_layers.add(x["layer"])
        if x["category"] == "ssm_projection":
            scan_layers.add(x["layer"])
    cfg = inv["config"]
    state = STATE_SPECS[model]
    assert state["layers"] == len(scan_layers), (
        model,
        state["layers"],
        len(scan_layers),
    )
    return {
        "inv": inv,
        "fixed": fixed,
        "expert": [(n, k, len(ids)) for (_, _, n, k), ids in expert.items()],
        "params": total_params,
        "attn_layers": len(attn_layers),
        "scan_layers": len(scan_layers),
        "hidden": cfg["hidden_size"],
        "vocab": cfg["vocab_size"],
        "heads": cfg["num_attention_heads"],
        "kv_heads": cfg["num_key_value_heads"],
        "head_dim": cfg["head_dim"]
        or cfg["hidden_size"] // max(1, cfg["num_attention_heads"]),
        "top_k": cfg["num_experts_per_tok"],
        "state_elements": state["recurrent_elements"],
        "conv_state_elements": state["conv_elements"],
        "state_bytes_per_sequence": state["state_bytes_per_sequence"],
    }


def layout(design: str, mode: str) -> tuple[int, int, int]:
    if mode == "iso_tp":
        return 8, 8, 64
    mul_area = DESIGNS["Dense-Mul"][0]
    area = DESIGNS[design][0]
    budget_pes = max(1, math.floor(64 * mul_area / area))
    # Spend as much of the compute-area budget as possible without a highly
    # elongated array. Keep columns >= rows because projection N is large and
    # decode M can be only one; tie-break toward more output columns.
    candidates = (
        (r * c, -abs(c - r), c, r)
        for r in range(1, budget_pes + 1)
        for c in range(r, min(budget_pes // r, 2 * r) + 1)
    )
    _, _, cols, rows = max(candidates)
    return rows, cols, rows * cols


def e_sram(read_bytes: float, write_bytes: float, component: str) -> float:
    c = CACTI[component]
    line = int(c["line_bytes"])
    estimate = (
        ceil(read_bytes / line) * float(c["read_energy_nj"])
        + ceil(write_bytes / line) * float(c["write_energy_nj"])
    ) * 1e-6
    return estimate * CONFIG["sram_ptpx_calibration"][component]


def matrix(
    m: int, n: int, k: int, count: float, d: str, rows: int, cols: int, bw: float
) -> dict:
    if m <= 0 or count <= 0:
        return defaultdict(float)
    area, power, leak, wb, ab = DESIGNS[d]
    mt, nt = ceil(m / rows), ceil(n / cols)
    kt = ceil(k / CONFIG["fixed_k_tile"])
    cycles = mt * nt * (ceil(k / 16) + kt * drain_cycles(d)) * count
    active_cycles = mt * nt * ceil(k / 16) * count
    macs = m * n * k * count
    weight = n * k * wb / 8 * count
    # Optimistic weight-stationary DRAM reuse over M tiles; all PE/SRAM
    # re-reads are still charged below. Spill only when the matrix output
    # exceeds the fixed local output buffer.
    spill = max(0, m * n * ab / 8 - 2048) * count
    dram_read = weight + spill
    dram_write = spill
    compute_ms = cycles / FREQ * 1e3
    memory_ms = (dram_read + dram_write) / (bw * 1e9) * 1e3
    # Deliberately conservative: no compute/DRAM overlap within a projection.
    linear_ms = compute_ms + memory_ms
    wbuf = mt * n * k * wb / 8 * count
    ibuf = nt * m * k * ab / 8 * count
    obuf = m * n * ab / 8 * count
    sram_mj = (
        e_sram(wbuf, weight, "wbuf")
        + e_sram(ibuf, spill, "ibuf")
        + e_sram(obuf, obuf, "obuf")
    )
    dram_weight_mj = weight * 8 * CONFIG["dram_read_pj_bit"] * 1e-9
    dram_spill_mj = (
        spill * 8 * (CONFIG["dram_read_pj_bit"] + CONFIG["dram_write_pj_bit"]) * 1e-9
    )
    dram_mj = dram_weight_mj + dram_spill_mj
    return {
        "ms": linear_ms,
        "compute_ms": compute_ms,
        "memory_ms": memory_ms,
        "compute_mj": power * (rows * cols / 64) * active_cycles / FREQ * 1e3 * 1e-3,
        "sram_mj": sram_mj,
        "dram_mj": dram_mj,
        "dram_weight_mj": dram_weight_mj,
        "dram_spill_mj": dram_spill_mj,
        "dram_bytes": dram_read + dram_write,
        "macs": macs,
        "capacity_params": n * k,
        "scheduled_macs": cycles * rows * cols * 16,
    }


def add(acc: dict, part: dict) -> None:
    for key, val in part.items():
        acc[key] += val


def expected_unique(experts: int, assignments: int) -> float:
    if experts <= 0 or assignments <= 0:
        return 0.0
    return experts * (1.0 - (1.0 - 1.0 / experts) ** assignments)


def common_phase(
    p: dict, phase: str, batch: int, in_len: int, out_len: int, bw: float
) -> dict:
    a = p["attn_layers"]
    heads, kvh, hd = p["heads"], p["kv_heads"], p["head_dim"]
    kv_token_bytes = (
        2 * a * kvh * (hd * CONFIG["kv_bits"] / 8 + CONFIG["kv_scale_bytes_per_head"])
    )
    if phase == "prefill":
        tokens = batch * in_len
        pairs = batch * in_len * (in_len + 1) / 2
        kv_read = batch * kv_token_bytes * prefill_read_tokens(in_len)
        kv_write = tokens * kv_token_bytes
        state_read = 0
        state_write = batch * p["state_bytes_per_sequence"]
    else:
        tokens = batch * out_len
        decode = decode_pairs(in_len, out_len)
        pairs = batch * decode["compute_pairs"]
        kv_read = batch * decode["hbm_read_pairs"] * kv_token_bytes
        kv_write = tokens * kv_token_bytes
        state_read = state_write = tokens * p["state_bytes_per_sequence"]
    scores = pairs * a * heads
    attn_macs = 2 * scores * hd
    attn_ms = attn_macs / CONFIG["attention_macs_per_second"] * 1e3
    softmax_ms = scores / CONFIG["attention_softmax_scores_per_second"] * 1e3
    scan_ops = tokens * p["state_elements"]
    scan_ms = scan_ops / CONFIG["attention_macs_per_second"] * 1e3
    dram_read = kv_read + state_read
    dram_write = kv_write + state_write
    kv_mem_ms = (kv_read + kv_write) / (bw * 1e9) * 1e3
    state_mem_ms = (state_read + state_write) / (bw * 1e9) * 1e3
    mem_ms = kv_mem_ms + state_mem_ms
    # Match the linear-stage serial contract; no attention/DRAM overlap.
    ms = attn_ms + softmax_ms + scan_ms + mem_ms
    dram_kv_mj = (
        kv_read * 8 * CONFIG["dram_read_pj_bit"]
        + kv_write * 8 * CONFIG["dram_write_pj_bit"]
    ) * 1e-9
    dram_state_mj = (
        state_read * 8 * CONFIG["dram_read_pj_bit"]
        + state_write * 8 * CONFIG["dram_write_pj_bit"]
    ) * 1e-9
    dram_mj = dram_kv_mj + dram_state_mj
    attn_mj = (
        CONFIG["attention_power_mw"] * attn_ms
        + CONFIG.get("scan_power_mw", CONFIG["attention_power_mw"]) * scan_ms
    ) * 1e-3 + scores * CONFIG["attention_softmax_pj_per_score"] * 1e-9
    return {
        "ms": ms,
        "attn_mj": attn_mj,
        "dram_mj": dram_mj,
        "dram_bytes": dram_read + dram_write,
        "kv_bytes": kv_read + kv_write,
        "state_bytes": state_read + state_write,
        "dram_kv_mj": dram_kv_mj,
        "dram_state_mj": dram_state_mj,
        "attn_ms": attn_ms + softmax_ms,
        "scan_ms": scan_ms,
        "memory_ms": mem_ms,
        "kv_memory_ms": kv_mem_ms,
        "state_memory_ms": state_mem_ms,
    }


def run_one(
    p: dict,
    d: str,
    mode: str,
    phase: str,
    batch: int,
    in_len: int,
    out_len: int,
    bw: float,
    scenario: str,
) -> dict:
    rows, cols, pe_count = layout(d, mode)
    acc = defaultdict(float)
    tokens = batch * (in_len if phase == "prefill" else out_len)
    matrix_m = batch * in_len if phase == "prefill" else batch
    repetitions = 1 if phase == "prefill" else out_len
    for n, k in p["fixed"]:
        add(acc, matrix(matrix_m, n, k, repetitions, d, rows, cols, bw))
    for n, k, experts in p["expert"]:
        assignments = matrix_m * (p["top_k"] or 1)
        unique = min(experts, expected_unique(experts, assignments))
        if unique:
            base_m = math.floor(assignments / unique)
            extra = assignments - base_m * unique
            if base_m:
                add(
                    acc,
                    matrix(
                        base_m, n, k, (unique - extra) * repetitions, d, rows, cols, bw
                    ),
                )
            if extra:
                add(
                    acc,
                    matrix(base_m + 1, n, k, extra * repetitions, d, rows, cols, bw),
                )
    # LM head: only final prefill token per request, every decode step.
    add(acc, matrix(batch, p["vocab"], p["hidden"], repetitions, d, rows, cols, bw))
    common = common_phase(p, phase, batch, in_len, out_len, bw)
    add(acc, common)
    wb = DESIGNS[d][3]
    # Resident capacity includes all experts, embedding/LM head, FP8 KV and
    # BF16 recurrent state. Output logits are not retained.
    weight_capacity = (p["params"] + p["vocab"] * p["hidden"]) * wb / 8
    kv_capacity = (
        batch
        * (in_len + out_len)
        * 2
        * p["attn_layers"]
        * p["kv_heads"]
        * (p["head_dim"] * CONFIG["kv_bits"] / 8 + CONFIG["kv_scale_bytes_per_head"])
    )
    state_capacity = batch * p["state_bytes_per_sequence"]
    capacity_gb = (weight_capacity + kv_capacity + state_capacity) / 1e9
    feasible = capacity_gb <= CONFIG["memory_capacity_gb"]
    leak_mw = (
        DESIGNS[d][2] * (pe_count / 64)
        + CONFIG["local_sram_leakage_mw"]
        + CONFIG["attention_leakage_mw"]
    )
    # SOTA leakage comes from their archived PT-PX power.rpt; it is not a
    # common-legal-trace run, unlike the four main designs.
    leak_mj = leak_mw * acc["ms"] * 1e-3
    compute, sram, dram, attn = (
        acc[x] for x in ("compute_mj", "sram_mj", "dram_mj", "attn_mj")
    )
    energy = compute + sram + dram + attn + leak_mj
    ratio = acc["macs"] / acc["scheduled_macs"] if acc["scheduled_macs"] else 0
    row = {
        "scenario": scenario,
        "model": p["inv"]["model"],
        "design": d,
        "mode": mode,
        "phase": phase,
        "batch": batch,
        "in_len": in_len,
        "out_len": out_len,
        "bw": bw,
        "feasible": "Y" if feasible else "N",
        "capacity_gb": capacity_gb,
        "ttft_ms": acc["ms"] if phase == "prefill" and feasible else "",
        "tbt_ms": acc["ms"] / out_len if phase == "decode" and feasible else "",
        "tps": tokens / (acc["ms"] / 1e3) if feasible else "",
        "energy_per_token_mJ": energy / tokens if feasible else "",
        "e_compute": compute / tokens if feasible else "",
        "e_sram": sram / tokens if feasible else "",
        "e_dram": dram / tokens if feasible else "",
        "e_attn": attn / tokens if feasible else "",
        "e_leak": leak_mj / tokens if feasible else "",
        "e_dram_weight": acc["dram_weight_mj"] / tokens if feasible else "",
        "e_dram_linear_spill": acc["dram_spill_mj"] / tokens if feasible else "",
        "e_dram_kv": acc["dram_kv_mj"] / tokens if feasible else "",
        "e_dram_state": acc["dram_state_mj"] / tokens if feasible else "",
        "utilization": ratio,
        "saving_vs_mul": "",
        "saving_vs_sa": "",
        "saving_vs_3a": "",
        "saving_vs_m2x": "",
        "saving_vs_nv": "",
        "saving_vs_msq_a4": "",
        "saving_vs_msq_a8": "",
        "linear_ms": acc["ms"] - common["ms"],
        "attention_scan_ms": common["ms"],
        "compute_service_ms": acc["compute_ms"],
        "linear_memory_service_ms": acc["memory_ms"] - common["memory_ms"],
        "attention_compute_ms": common["attn_ms"],
        "attention_kv_memory_ms": common["kv_memory_ms"],
        "other_scan_ms": common["scan_ms"],
        "other_state_memory_ms": common["state_memory_ms"],
        "dram_bytes": acc["dram_bytes"],
        "kv_bytes": common["kv_bytes"],
        "state_bytes": common["state_bytes"],
        "pe_count": pe_count,
        "array_rows": rows,
        "array_cols": cols,
        "energy_sum_error_mJ": energy - (compute + sram + dram + attn + leak_mj),
        "notes": "" if feasible else "CAPACITY_EXCEEDED",
    }
    return row


def annotate(rows: list[dict]) -> None:
    lookup = {
        (
            r["scenario"],
            r["model"],
            r["mode"],
            r["phase"],
            r["batch"],
            r["in_len"],
            r["out_len"],
            r["bw"],
            r["design"],
        ): r
        for r in rows
    }
    for r in rows:
        key = (
            r["scenario"],
            r["model"],
            r["mode"],
            r["phase"],
            r["batch"],
            r["in_len"],
            r["out_len"],
            r["bw"],
        )
        if r["feasible"] != "Y":
            continue
        for col, base in (
            ("saving_vs_mul", "Dense-Mul"),
            ("saving_vs_sa", "Dense-SA"),
            ("saving_vs_3a", "Dense-3A"),
            ("saving_vs_m2x", "M2XFP"),
            ("saving_vs_nv", "NV-M2XFP"),
            ("saving_vs_msq_a4", "MSQ-A4"),
            ("saving_vs_msq_a8", "MSQ-A8"),
        ):
            b = lookup.get(key + (base,))
            if b and b["feasible"] == "Y":
                r[col] = 1 - r["energy_per_token_mJ"] / b["energy_per_token_mJ"]
                core = 1 - DESIGNS[r["design"]][1] / DESIGNS[base][1]
                r["upper_ratio_" + col.removeprefix("saving_")] = (
                    r[col] / core if core > 0 else ""
                )


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
