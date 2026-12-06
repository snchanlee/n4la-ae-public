#!/usr/bin/env python3
"""64 replicated 8x8 arrays with a CACTI-banked L2 and four HBM3 stacks.

This is an analytical, fixed-batch counterfactual. Serial timing remains the
default; operator-overlap modes are used by the 256-core sensitivity study.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
_base_spec = importlib.util.spec_from_file_location(
    "n4la_bounded_base", HERE.parent / "run.py"
)
if not _base_spec or not _base_spec.loader:
    raise RuntimeError("Cannot load bounded-study base simulator")
base = importlib.util.module_from_spec(_base_spec)
sys.modules[_base_spec.name] = base
_base_spec.loader.exec_module(base)

CORES = 64
ROWS = COLS = 8
HBM_STACKS = int(base.CONFIG["hbm_stacks"])
HBM_STACK_GB = float(base.CONFIG["hbm_gb_per_stack"])
HBM_STACK_GBS = 819
HBM_CAPACITY_GB = HBM_STACKS * HBM_STACK_GB
assert HBM_CAPACITY_GB == base.CONFIG["memory_capacity_gb"]
HBM_PEAK_GBS = HBM_STACKS * HBM_STACK_GBS
L2_BANKS = 128
L2_BYTES = 4 * 1024 * 1024
LINE_BYTES = 64
ATTENTION_SCALE = 4
FREQ = base.FREQ
if str(HERE.parent) not in sys.path:
    sys.path.append(str(HERE.parent))
import tiled_roofline  # noqa: E402 -- preserved backend needs the path above


def minimum_l2_bytes(cores: int = CORES) -> tuple[float, dict[str, float]]:
    # One K=1840 tile per core, double buffered. The output tile is 8x8.
    footprints = {}
    for design, (_, _, _, wb, ab) in base.DESIGNS.items():
        one_tile = (
            ROWS * base.CONFIG["fixed_k_tile"] * (wb + ab) / 8 + ROWS * COLS * ab / 8
        )
        footprints[design] = cores * 2 * one_tile
    return max(footprints.values()), footprints


def pipeline_time(
    compute_ms: float,
    l2_ms: float,
    hbm_ms: float,
    waves_per_step: float,
    timing_mode: str,
    buffer_slots: int = 2,
    unhidden_fraction: float = 0.0,
) -> dict:
    """Per-operator latency with one startup/drain per dependent decode step.

    Total service times already include all waves. For W waves per step,
    sum(stage totals) - max(stage totals), divided by W, is the prologue and
    epilogue of a steady-state pipeline. Existing compute pipeline-drain cycles
    remain in compute_ms and are not charged separately.
    """
    if not 0.0 <= unhidden_fraction <= 1.0:
        raise ValueError("unhidden_fraction must be in [0, 1]")
    serial = compute_ms + l2_ms + hbm_ms
    if timing_mode == "serial" or buffer_slots == 1:
        return {
            "ms": serial,
            "critical_compute_ms": compute_ms,
            "critical_l2_ms": l2_ms,
            "critical_hbm_ms": hbm_ms,
            "critical_overhead_ms": 0.0,
            "linear_unhidden_ms": 0.0,
            "linear_overlap_savings_ms": 0.0,
        }
    if timing_mode == "overlap_full":
        floor = max(compute_ms, l2_ms, hbm_ms)
        critical = (
            (compute_ms, 0.0, 0.0)
            if compute_ms >= l2_ms and compute_ms >= hbm_ms
            else (0.0, l2_ms, 0.0) if l2_ms >= hbm_ms else (0.0, 0.0, hbm_ms)
        )
    elif timing_mode == "overlap_mem_serial":
        memory = l2_ms + hbm_ms
        floor = max(compute_ms, memory)
        critical = (
            (compute_ms, 0.0, 0.0) if compute_ms >= memory else (0.0, l2_ms, hbm_ms)
        )
    else:
        raise ValueError(f"Unknown timing mode: {timing_mode}")
    overhead = (serial - floor) / max(1.0, waves_per_step)
    # A measured transfer schedule may fail to hide some steady-state work
    # even with two buffers (bank conflicts, DMA dependency, etc.). This is a
    # common sensitivity parameter, never a design-specific speed bonus.
    exposed = unhidden_fraction * (serial - floor - overhead)
    overhead += exposed
    return {
        "ms": floor + overhead,
        "critical_compute_ms": critical[0],
        "critical_l2_ms": critical[1],
        "critical_hbm_ms": critical[2],
        "critical_overhead_ms": overhead,
        "linear_unhidden_ms": exposed,
        "linear_overlap_savings_ms": serial - floor - overhead,
    }


@lru_cache(maxsize=16384)
def _ready_bank_lines(active_cores: int, banks: int, q: float, depth: float) -> float:
    offered = active_cores * q
    occupied = banks * (-math.expm1(offered * depth * math.log1p(-1 / banks)))
    return min(offered, occupied, banks)


def l2_port_bandwidth_gbs(active_cores: int, l2: dict, policy: dict | None) -> float:
    """Assumed port-limited throughput with a finite-request bank proxy.

    This is a sensitivity model, not a measured address/bank trace. A core
    issues at most q 64-B L2 requests/cycle; d outstanding requests/core
    expose roughly q*d*A bank choices. The occupancy expression caps the
    number of banks expected to have at least one ready request. It cannot
    identify pathological address aliasing or controller head-of-line stalls.
    """
    if policy is None:
        return l2["ideal_port_gbs"]
    banks = int(l2["banks"])
    q = float(policy["requests_per_core_cycle"])
    d = float(policy["outstanding_per_core"])
    if banks < 1 or q <= 0 or d < 1:
        raise ValueError("Invalid L2 port/bank sensitivity configuration")
    served = _ready_bank_lines(active_cores, banks, q, d)
    clock = min(FREQ, 1e9 / l2["cycle_time_ns"])
    return max(1e-12, served * LINE_BYTES * clock / 1e9)


def matrix64(
    m: int,
    n: int,
    k: int,
    multiplicity: float,
    steps: int,
    design: str,
    hbm_gbs: float,
    l2: dict,
    cores: int = CORES,
    timing_mode: str = "serial",
    contention: dict | None = None,
) -> dict:
    if contention and contention.get("traffic_contract") == "capacity_tiled_v1":
        return tiled_roofline.matrix(
            m,
            n,
            k,
            multiplicity,
            steps,
            design,
            hbm_gbs,
            l2,
            cores,
            timing_mode,
            contention,
            sys.modules[__name__],
        )
    if multiplicity <= 0 or m <= 0:
        return defaultdict(float)
    count = multiplicity * steps
    part = base.matrix(m, n, k, count, design, ROWS, COLS, hbm_gbs)
    mt, nt = base.ceil(m / ROWS), base.ceil(n / COLS)
    k_cycles = base.ceil(k / 16) + base.ceil(
        k / base.CONFIG["fixed_k_tile"]
    ) * base.drain_cycles(design)
    wb, ab = base.DESIGNS[design][3:5]
    weight = n * k * wb / 8 * count
    spill = max(0, m * n * ab / 8 - 2048) * count
    activation = m * k * ab / 8 * count
    activation_one = m * k * ab / 8
    tile_bytes = (
        ROWS * base.CONFIG["fixed_k_tile"] * (wb + ab) / 8 + ROWS * COLS * ab / 8
    )

    # Choose the M/N partition by the selected operator-latency objective,
    # not maximum PE occupancy. A larger card may deliberately idle some cores
    # when extra partitions would replicate too much weight/activation data.
    # This avoids falsely making an enlarged core array slower by policy.
    def candidate_values(limit: int) -> list[int]:
        top = min(limit, cores)
        vals = {1, top}
        v = 1
        while v <= top:
            vals.add(v)
            v *= 2
        for v in range(1, math.isqrt(cores) + 1):
            if cores % v == 0:
                if v <= top:
                    vals.add(v)
                if cores // v <= top:
                    vals.add(cores // v)
        # Keep every 640-core reference partition available when sizing a
        # larger iso-area design; extra cores must not remove a legal map.
        for v in range(1, math.isqrt(640) + 1):
            if 640 % v == 0:
                if v <= top:
                    vals.add(v)
                if 640 // v <= top:
                    vals.add(640 // v)
        return sorted(vals)

    candidates = []
    for p_m in candidate_values(mt):
        for p_n in candidate_values(min(nt, cores // p_m)):
            expert_groups = max(1, cores // (p_m * p_n))
            wave_count = (
                base.ceil(mt / p_m)
                * base.ceil(nt / p_n)
                * max(1.0, multiplicity / expert_groups)
                * steps
            )
            cm = wave_count * k_cycles / FREQ * 1e3
            lr = weight * p_m + activation * p_n
            # Only active cores occupy concurrent L2 tile slots. Idle cores
            # remain physically present and pay leakage but do not pin tiles.
            active_groups = min(expert_groups, base.ceil(multiplicity))
            active_cores = p_m * p_n * active_groups
            l2_gbs = l2_port_bandwidth_gbs(active_cores, l2, contention)
            residual_l2 = L2_BYTES - active_cores * 2 * tile_bytes
            activation_hbm = 0 if activation_one <= residual_l2 else activation
            dr = weight + activation_hbm
            lw = dr + spill
            lm = (lr + lw) / (l2_gbs * 1e9) * 1e3
            hm = (dr + spill) / (hbm_gbs * 1e9) * 1e3
            objective = pipeline_time(
                cm,
                lm,
                hm,
                wave_count / steps,
                timing_mode,
                2 if contention is None else int(contention["buffer_slots"]),
                (
                    0.0
                    if contention is None
                    else float(contention.get("linear_unhidden_fraction", 0.0))
                ),
            )["ms"]
            candidates.append(
                (
                    objective,
                    cm,
                    lr,
                    activation_hbm,
                    p_m,
                    p_n,
                    active_cores,
                    wave_count,
                    l2_gbs,
                )
            )
    _, compute_ms, l2_read, activation_hbm, p_m, p_n, active_cores, waves, l2_gbs = min(
        candidates
    )
    dram_read = weight + activation_hbm
    dram_write = spill
    # HBM fills and output writeback touch L2 once; pinned activations still
    # incur their modeled L2 reads. KV/state bypass L2 as in the base model.
    l2_write = dram_read + spill
    dram_mj = (
        dram_read * 8 * base.CONFIG["dram_read_pj_bit"]
        + dram_write * 8 * base.CONFIG["dram_write_pj_bit"]
    ) * 1e-9
    dram_ms = (dram_read + dram_write) / (hbm_gbs * 1e9) * 1e3
    l2_ms = (l2_read + l2_write) / (l2_gbs * 1e9) * 1e3
    l2_mj = (
        base.ceil(l2_read / LINE_BYTES) * l2["read_energy_nj"]
        + base.ceil(l2_write / LINE_BYTES) * l2["write_energy_nj"]
    ) * 1e-6
    part["compute_ms"] = compute_ms
    # Per-operator diagnostics, used by the independent tile trace audit.
    part["mapping_p_m"] = p_m
    part["mapping_p_n"] = p_n
    part["mapping_active_cores"] = active_cores
    part["mapping_waves"] = waves
    part["mapping_l2_gbs"] = l2_gbs
    part["scheduled_macs"] = compute_ms / 1e3 * FREQ * cores * ROWS * COLS * 16
    part["memory_ms"] = dram_ms
    part["dram_mj"] = dram_mj
    part["dram_weight_mj"] = weight * 8 * base.CONFIG["dram_read_pj_bit"] * 1e-9
    part["dram_spill_mj"] = dram_mj - part["dram_weight_mj"]
    part["dram_bytes"] = dram_read + dram_write
    part["l2_ms"] = l2_ms
    part["l2_mj"] = l2_mj
    part["l2_read_bytes"] = l2_read
    part["l2_write_bytes"] = l2_write
    part["l2_contention_ms"] = (
        (l2_read + l2_write) / 1e9 * 1e3 * (1 / l2_gbs - 1 / l2["ideal_port_gbs"])
    )
    part["l2_port_limited_ops"] = float(l2_gbs < l2["ideal_port_gbs"] - 1e-9)
    pipe = pipeline_time(
        compute_ms,
        l2_ms,
        dram_ms,
        waves / steps,
        timing_mode,
        2 if contention is None else int(contention["buffer_slots"]),
        (
            0.0
            if contention is None
            else float(contention.get("linear_unhidden_fraction", 0.0))
        ),
    )
    if contention is not None:
        setup_ns = (
            l2["access_time_ns"]
            + float(contention["dma_setup_cycles"]) * 1e9 / FREQ
            + float(contention["hbm_first_byte_ns"])
        )
        setup_ms = steps * setup_ns / 1e6
        pipe["ms"] += setup_ms
        pipe["critical_overhead_ms"] += setup_ms
        part["linear_startup_ms"] = setup_ms
    part.update(pipe)
    return part


def common_phase64(
    p: dict,
    phase: str,
    batch: int,
    in_len: int,
    out_len: int,
    hbm_gbs: float,
    timing_mode: str,
    contention: dict | None = None,
) -> dict:
    common = base.common_phase(p, phase, batch, in_len, out_len, hbm_gbs)
    if timing_mode == "serial":
        common.update(
            {
                "attention_overlap_savings_ms": 0.0,
                "critical_attention_ms": common["attn_ms"] + common["scan_ms"],
                "critical_kv_ms": common["kv_memory_ms"],
                "critical_other_ms": common["state_memory_ms"],
                "critical_attention_overhead_ms": 0.0,
                "attention_startup_ms": 0.0,
            }
        )
        return common
    a, heads, kvh, hd = (p["attn_layers"], p["heads"], p["kv_heads"], p["head_dim"])
    kv_token_bytes = (
        2
        * a
        * kvh
        * (hd * base.CONFIG["kv_bits"] / 8 + base.CONFIG["kv_scale_bytes_per_head"])
    )
    if phase == "prefill":
        tokens = batch * in_len
        pairs = batch * in_len * (in_len + 1) / 2
        steps = 1
    else:
        tokens = batch * out_len
        pairs = batch * base.decode_pairs(in_len, out_len)["compute_pairs"]
        steps = out_len
    scores = pairs * a * heads
    dot_ms = scores * hd / base.CONFIG["attention_macs_per_second"] * 1e3
    softmax_ms = scores / base.CONFIG["attention_softmax_scores_per_second"] * 1e3
    kv_write_ms = tokens * kv_token_bytes / (hbm_gbs * 1e9) * 1e3
    kv_read_ms = common["kv_memory_ms"] - kv_write_ms
    # The 64-token attention tile is a throughput-modeling quantum, not a
    # measured physical buffer. Each decode step is dependent on the prior.
    waves_per_step = max(1, base.ceil(pairs / steps / 64))
    slots = 2 if contention is None else int(contention["buffer_slots"])
    qk = pipeline_time(dot_ms, 0.0, kv_read_ms / 2, waves_per_step, timing_mode, slots)
    av = pipeline_time(dot_ms, 0.0, kv_read_ms / 2, waves_per_step, timing_mode, slots)
    new_ms = (
        qk["ms"]
        + softmax_ms
        + av["ms"]
        + kv_write_ms
        + common["scan_ms"]
        + common["state_memory_ms"]
    )
    startup_ms = (
        0.0
        if contention is None
        else 3 * steps * float(contention["hbm_first_byte_ns"]) / 1e6
    )
    # First-result latency delta for each sequential QK/AV layer stream.
    # Heads/batch share the existing tiled throughput schedule. Conversion
    # throughput/energy and extra local wiring are not physically calibrated.
    startup_ms += (
        2
        * p["attn_layers"]
        * steps
        * base.CONFIG.get("attention_extra_pipeline_cycles", 0)
        / FREQ
        * 1e3
    )
    new_ms += startup_ms
    common.update(
        {
            "ms": new_ms,
            "attention_overlap_savings_ms": (
                common["attn_ms"]
                + common["scan_ms"]
                + common["memory_ms"]
                - (new_ms - startup_ms)
            ),
            "critical_attention_ms": (
                qk["critical_compute_ms"]
                + av["critical_compute_ms"]
                + softmax_ms
                + common["scan_ms"]
            ),
            "critical_kv_ms": (
                qk["critical_hbm_ms"] + av["critical_hbm_ms"] + kv_write_ms
            ),
            "critical_other_ms": common["state_memory_ms"],
            "critical_attention_overhead_ms": (
                qk["critical_overhead_ms"] + av["critical_overhead_ms"] + startup_ms
            ),
            "attention_startup_ms": startup_ms,
        }
    )
    return common


def run_one(
    p: dict,
    design: str,
    phase: str,
    batch: int,
    hbm_gbs: float,
    l2: dict,
    in_len: int = 4096,
    out_len: int = 1024,
    cores: int = CORES,
    timing_mode: str = "serial",
    contention: dict | None = None,
) -> dict:
    acc = defaultdict(float)
    matrix_m = batch * in_len if phase == "prefill" else batch
    steps = 1 if phase == "prefill" else out_len
    for n, k in p["fixed"]:
        base.add(
            acc,
            matrix64(
                matrix_m,
                n,
                k,
                1,
                steps,
                design,
                hbm_gbs,
                l2,
                cores,
                timing_mode,
                contention,
            ),
        )
    for n, k, experts in p["expert"]:
        assignments = matrix_m * (p["top_k"] or 1)
        unique = min(experts, base.expected_unique(experts, assignments))
        if unique:
            per_expert = assignments / unique
            lo = math.floor(per_expert)
            hi_count = assignments - lo * unique
            if lo:
                base.add(
                    acc,
                    matrix64(
                        lo,
                        n,
                        k,
                        unique - hi_count,
                        steps,
                        design,
                        hbm_gbs,
                        l2,
                        cores,
                        timing_mode,
                        contention,
                    ),
                )
            if hi_count:
                base.add(
                    acc,
                    matrix64(
                        lo + 1,
                        n,
                        k,
                        hi_count,
                        steps,
                        design,
                        hbm_gbs,
                        l2,
                        cores,
                        timing_mode,
                        contention,
                    ),
                )
    base.add(
        acc,
        matrix64(
            batch,
            p["vocab"],
            p["hidden"],
            1,
            steps,
            design,
            hbm_gbs,
            l2,
            cores,
            timing_mode,
            contention,
        ),
    )
    common = common_phase64(
        p, phase, batch, in_len, out_len, hbm_gbs, timing_mode, contention
    )
    base.add(acc, common)
    wb = base.DESIGNS[design][3]
    weight_bytes = (p["params"] + p["vocab"] * p["hidden"]) * wb / 8
    kv_bytes = (
        batch
        * (in_len + out_len)
        * 2
        * p["attn_layers"]
        * p["kv_heads"]
        * (
            p["head_dim"] * base.CONFIG["kv_bits"] / 8
            + base.CONFIG["kv_scale_bytes_per_head"]
        )
    )
    state_bytes = batch * p["state_bytes_per_sequence"]
    capacity_gb = (weight_bytes + kv_bytes + state_bytes) / 1e9
    feasible = capacity_gb <= HBM_CAPACITY_GB
    total_ms = acc["ms"]
    tokens = batch * (in_len if phase == "prefill" else out_len)
    local_leak_mw = cores * (
        base.DESIGNS[design][2] + base.CONFIG["local_sram_leakage_mw"]
    )
    l2_leak_mw = l2["leakage_mw"]
    attention_leak_mw = base.CONFIG["attention_leakage_mw"]
    leak_mj = (local_leak_mw + l2_leak_mw + attention_leak_mw) * total_ms * 1e-3
    compute_mj = acc["compute_mj"]
    sram_mj = acc["sram_mj"]
    l2_mj = acc["l2_mj"]
    dram_mj = acc["dram_mj"]
    attn_mj = acc["attn_mj"]
    energy_mj = compute_mj + sram_mj + l2_mj + dram_mj + attn_mj + leak_mj
    return {
        "model": p["inv"]["model"],
        "design": design,
        "phase": phase,
        "timing_mode": timing_mode,
        "batch": batch,
        "in_len": in_len,
        "out_len": out_len,
        "cores": cores,
        "array_rows": ROWS,
        "array_cols": COLS,
        "hbm_gbs": hbm_gbs,
        "hbm_capacity_gb": HBM_CAPACITY_GB,
        "l2_mib": L2_BYTES / 2**20,
        "l2_banks": L2_BANKS,
        "l2_gbs": l2["ideal_port_gbs"],
        "feasible": "Y" if feasible else "N",
        "capacity_gb": capacity_gb,
        "weight_capacity_gb": weight_bytes / 1e9,
        "kv_capacity_gb": kv_bytes / 1e9,
        "state_capacity_gb": state_bytes / 1e9,
        "state_bytes_per_sequence": p["state_bytes_per_sequence"],
        "ttft_ms": total_ms if phase == "prefill" and feasible else "",
        "tbt_ms": total_ms / out_len if phase == "decode" and feasible else "",
        "tps": tokens / (total_ms / 1e3) if feasible else "",
        "tok_per_j": 1000 * tokens / energy_mj if feasible else "",
        "energy_per_token_mj": energy_mj / tokens if feasible else "",
        "compute_ms": acc["compute_ms"],
        "l2_ms": acc["l2_ms"],
        "linear_hbm_ms": acc["memory_ms"] - common["memory_ms"],
        "attention_ms": common["attn_ms"],
        "kv_hbm_ms": common["kv_memory_ms"],
        "other_ms": common["scan_ms"] + common["state_memory_ms"],
        "linear_overlap_savings_ms": acc["linear_overlap_savings_ms"],
        "linear_unhidden_ms": acc["linear_unhidden_ms"],
        "attention_overlap_savings_ms": common["attention_overlap_savings_ms"],
        "critical_compute_ms": acc["critical_compute_ms"],
        "critical_l2_ms": acc["critical_l2_ms"],
        "critical_linear_hbm_ms": acc["critical_hbm_ms"],
        "critical_attention_ms": common["critical_attention_ms"],
        "critical_kv_ms": common["critical_kv_ms"],
        "critical_other_ms": common["critical_other_ms"],
        "critical_overhead_ms": (
            acc["critical_overhead_ms"] + common["critical_attention_overhead_ms"]
        ),
        "compute_mj": compute_mj,
        "local_sram_mj": sram_mj,
        "l2_dynamic_mj": l2_mj,
        "dram_mj": dram_mj,
        "dram_weight_mj": acc["dram_weight_mj"],
        "dram_kv_mj": acc["dram_kv_mj"],
        "dram_other_mj": acc["dram_spill_mj"] + acc["dram_state_mj"],
        "attention_mj": attn_mj,
        "leakage_mj": leak_mj,
        "l2_read_bytes": acc["l2_read_bytes"],
        "l2_write_bytes": acc["l2_write_bytes"],
        "l2_contention_ms": acc["l2_contention_ms"],
        "l2_port_limited_ops": acc["l2_port_limited_ops"],
        "linear_startup_ms": acc["linear_startup_ms"],
        "attention_startup_ms": common["attention_startup_ms"],
        "dram_bytes": acc["dram_bytes"],
        "utilization": (
            acc["macs"] / acc["scheduled_macs"] if acc["scheduled_macs"] else 0
        ),
        "energy_sum_error_mj": energy_mj
        - (compute_mj + sram_mj + l2_mj + dram_mj + attn_mj + leak_mj),
    }
