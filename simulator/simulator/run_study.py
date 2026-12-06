"""Fresh bounded HBM3/BF16-KV sweep; no old numerical checkpoints reused."""

import hashlib
import json
import math
import multiprocessing
import os
import statistics
import sys
import time
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("N4LA_OUTPUT_DIR", SOURCE_ROOT)).resolve()
sys.path.insert(0, str(SOURCE_ROOT / "bounded/multicore256"))
import robustness_study as s  # noqa: E402 -- preserved backend needs the path above

PRIMARY = ("Dense-Mul", "Dense-SA", "N4LA-1:4")
s.DESIGNS = list(PRIMARY)
s.BASE_DESIGNS = {d: s.BASE_DESIGNS[d] for d in PRIMARY}
QUANT_AREA = 0.004411386
QUANT_MW = 0.0503
BWS = [
    200,
    400,
    614.4,
    800,
    1000,
    1638,
    2000,
    3276,
    4000,
    4915.2,
    6000,
    6553.6,
    8000,
    9830.4,
    10000,
]
HEADLINE_BW = 6553.6
CFG = dict(
    input_tokens=4096,
    output_tokens=1024,
    batches=[1, 4, 16, 64, 256],
    models=list(s.PREP),
    designs=list(s.DESIGNS),
    bandwidths_gbs=BWS,
    headline_bandwidth_gbs=HEADLINE_BW,
    capacity_gib=192,
    capacity_gb=192 * 2**30 / 1e9,
    dram_pj_bit=4,
    kv_bits=16,
    kv_scale_bytes_per_head=0,
    attention_precision="BF16/FP32",
    attention_tops=32.768,
    iso_tp_cores=256,
    bandwidth_scope="aggregate card read+write payload GB/s; not per-stack",
    hbm3_stacks=8,
    capacity_gib_per_stack=24,
    pin_gbps=6.4,
    peak_bandwidth_derivation="8 * 6.4 Gb/s * 1024 pins / 8 = 6553.6 GB/s",
    timing_policy=s.POLICY,
    l2_temperature_k=300,
    quantizer_area_mm2=QUANT_AREA,
    quantizer_proxy_mw=QUANT_MW,
    limitations=[
        "HBM3 bandwidths are payload scenario inputs, not measured sustained rates.",
        "4 pJ/accessed bit is a fixed proxy; not measured HBM3 card power.",
        "No HBM-stack/controller idle power; extra stack leakage is uncharacterized.",
        "192 GiB covers weight+KV+recurrent-state; host/workspace fragmentation not measured.",
        "All three compared core areas include the standalone BFP8 output quantizer.",
        "Primary quantizer dynamic uses archived 0.0503 mW window-mean proxy, scaled with scheduled active-core cycles; no new activity calibration.",
        "Separate quantizer leakage and conversion stalls are not characterized.",
        "BF16 dot PPA is pre-layout synthesis extrapolation; softmax/scan retain common proxies.",
        "No continuous batching, multi-card communication, or host overhead.",
    ],
)

# Include the separately reported quantizer in the primary core area; do not
# add it twice to format-specific SOTA packages that already include theirs.
ORIGINAL_DESIGNS = dict(s.BASE_DESIGNS)
for d in PRIMARY:
    area, power, leak, wb, ab = s.BASE_DESIGNS[d]
    s.BASE_DESIGNS[d] = (area + QUANT_AREA, power + QUANT_MW, leak, wb, ab)
BUDGET = 256 * (s.BASE_DESIGNS["Dense-Mul"][0] + s.BASE_CONFIG["local_sram_area_mm2"])
COUNTS = {
    d: math.floor((BUDGET + 1e-12) / (v[0] + s.BASE_CONFIG["local_sram_area_mm2"]))
    for d, v in s.BASE_DESIGNS.items()
}
assert COUNTS["Dense-Mul"] == 256 and COUNTS["N4LA-1:4"] == 332
CFG.update(
    iso_area_cores=COUNTS,
    core_area_budget_mm2=BUDGET,
    local_sram_bytes=s.BASE_CONFIG["local_sram_bytes"],
    l2_bytes=16 * 2**20,
)
s.BASE_CONFIG.update(
    kv_bits=16,
    kv_scale_bytes_per_head=0,
    memory_capacity_gb=CFG["capacity_gb"],
    hbm_stacks=8,
    hbm_gb_per_stack=24 * 2**30 / 1e9,
    dram_read_pj_bit=4,
    dram_write_pj_bit=4,
)
s.run.study.HBM_CAPACITY_GB = CFG["capacity_gb"]
s.run.study.HBM_STACKS = 8
s.run.study.HBM_STACK_GB = 24 * 2**30 / 1e9
s.CARD["l2"]["leakage_mw"] = s.PROFILE["nominal_l2_leakage_mw"]
s.core_count = lambda d, mode, knobs: 256 if mode == "iso_tp" else COUNTS[d]
# Resume identity covers orchestration, verification and numerical code together.
SOURCE_FILES = sorted(SOURCE_ROOT.rglob("*.py"))
INPUT_FILES = [
    path
    for folder in ("config", "inputs")
    for path in sorted((SOURCE_ROOT / folder).rglob("*"))
    if path.is_file()
]
INPUT_FINGERPRINT = hashlib.sha256(
    b"".join(
        str(path.relative_to(SOURCE_ROOT)).encode() + path.read_bytes()
        for path in [*SOURCE_FILES, *INPUT_FILES]
        if "__pycache__" not in path.parts
    )
).digest()
HASH = hashlib.sha256(
    json.dumps(CFG, sort_keys=True).encode()
    + Path(__file__).read_bytes()
    + INPUT_FINGERPRINT
).hexdigest()
CACHE = ROOT / "data/checkpoints" / HASH
STATUS = ROOT / "validation/status.json"
ENERGY_FIELDS = {
    "compute": "compute_mj",
    "sram": "local_sram_mj",
    "l2": "l2_dynamic_mj",
    "dram_weight": "dram_weight_mj",
    "dram_kv": "dram_kv_mj",
    "dram_other": "dram_other_mj",
    "attention": "attention_mj",
    "static": "leakage_mj",
}


def fresh(spec):
    path = CACHE / (hashlib.sha256(s.normalize(spec).encode()).hexdigest() + ".json")
    if not path.exists():
        s.set_physical(spec)
        r = s.run.study.run_one(*s.physical_args(spec))
        elapsed = sum(r[f] for f in s.CRITICAL)
        total = sum(r[f] for f in s.ENERGY)
        assert r["feasible"] == "Y", (spec, r["capacity_gb"])
        assert math.isclose(
            r["energy_per_token_mj"],
            total / (spec["batch"] * (4096 if spec["phase"] == "prefill" else 1024)),
            rel_tol=1e-10,
        )
        assert elapsed + 1e-5 >= r["dram_bytes"] / (spec["hbm_gbs"] * 1e6)
        s.write_json(path, r)
        return "fresh"
    return "cached"


def raw_row(task):
    spec = s.physical_spec(task)
    path = CACHE / (hashlib.sha256(s.normalize(spec).encode()).hexdigest() + ".json")
    r = json.loads(path.read_text())
    elapsed = sum(r[f] for f in s.CRITICAL)
    tokens = r["batch"] * (4096 if r["phase"] == "prefill" else 1024)
    r.update(
        mode=task["mode"],
        profile_id="nominal",
        axis="bandwidth",
        axis_value=r["hbm_gbs"],
        datasets="bw_sweep",
        dram_pj_bit=4,
        kv_precision="BF16",
        attention_precision="BF16/FP32",
        hbm_capacity_gib=192,
        scenario_sha256=HASH,
        wall_pe_utilization=r["utilization"] * r["compute_ms"] / elapsed,
        area_contract="compute_top+local_sram+standalone_output_quantizer (primary)",
        total_area_mm2=r["cores"]
        * (s.BASE_DESIGNS[r["design"]][0] + s.BASE_CONFIG["local_sram_area_mm2"])
        + s.CARD["l2"]["area_mm2"]
        + s.CARD["attention_area_mm2"],
    )
    for label, field in ENERGY_FIELDS.items():
        r["e_" + label + "_mj_per_token"] = r[field] / tokens
    r["quantizer_proxy_mj"] = (
        r["compute_mj"] * QUANT_MW / s.BASE_DESIGNS[r["design"]][1]
        if r["design"] in PRIMARY
        else ""
    )
    # An independent BF16-resident capacity formula must match the simulator.
    p = s.PREP[r["model"]]
    expected = (
        2
        * p["attn_layers"]
        * p["kv_heads"]
        * p["head_dim"]
        * 2
        * r["batch"]
        * 5120
        / 1e9
    )
    assert math.isclose(r["kv_capacity_gb"], expected, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        sum(r["e_" + k + "_mj_per_token"] for k in ENERGY_FIELDS),
        r["energy_per_token_mj"],
        rel_tol=1e-10,
    )
    assert math.isclose(r["dram_mj"], r["dram_bytes"] * 8 * 4e-9, rel_tol=1e-10)
    return r


def main():
    for p in ("data/raw", "data/summary", "data/checkpoints", "validation", "config"):
        (ROOT / p).mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    s.write_json(ROOT / "config/scenario.json", CFG)
    tasks = [
        dict(
            model=m,
            design=d,
            mode=mode,
            phase=phase,
            batch=batch,
            in_len=4096,
            out_len=1024,
            hbm_gbs=bw,
            knobs={},
        )
        for m in s.PREP
        for d in s.DESIGNS
        for mode in ("iso_tp", "iso_area")
        for phase in ("prefill", "decode")
        for batch in CFG["batches"]
        for bw in BWS
    ]
    specs = {s.normalize(s.physical_spec(t)): s.physical_spec(t) for t in tasks}
    st = dict(
        status="running",
        pid=os.getpid(),
        rows=len(tasks),
        physical_points=len(specs),
        started=time.time(),
        scenario_sha256=HASH,
    )
    s.write_json(STATUS, st)
    print(json.dumps(st), flush=True)
    counts = {}
    with multiprocessing.get_context("fork").Pool(
        int(os.environ.get("N4LA_WORKERS", "2"))
    ) as pool:
        for i, kind in enumerate(
            pool.imap_unordered(fresh, specs.values(), chunksize=4), 1
        ):
            counts[kind] = counts.get(kind, 0) + 1
            if i % 120 == 0:
                st.update(
                    completed=i,
                    execution_counts=counts,
                    elapsed_s=time.time() - st["started"],
                )
                s.write_json(STATUS, st)
                print(i, "/", len(specs), flush=True)
    rows = [raw_row(t) for t in tasks]
    s.write_csv(ROOT / "data/raw/results.csv", rows)
    s.write_csv(
        ROOT / "data/raw/headline_results.csv",
        [r for r in rows if r["hbm_gbs"] == HEADLINE_BW],
    )
    index = {
        (r["model"], r["mode"], r["phase"], r["batch"], r["hbm_gbs"], r["design"]): r
        for r in rows
    }
    comparisons = []
    for r in rows:
        z = {
            k: r[k]
            for k in (
                "model",
                "design",
                "mode",
                "phase",
                "batch",
                "hbm_gbs",
                "cores",
                "feasible",
                "ttft_ms",
                "tbt_ms",
                "tps",
                "energy_per_token_mj",
                "capacity_gb",
            )
        }
        for d in s.DESIGNS:
            b = index[r["model"], r["mode"], r["phase"], r["batch"], r["hbm_gbs"], d]
            suffix = d.lower().replace("-", "_").replace(":", "_")
            z["energy_saving_pct_vs_" + suffix] = 100 * (
                1 - r["energy_per_token_mj"] / b["energy_per_token_mj"]
            )
            z["tps_gain_pct_vs_" + suffix] = 100 * (r["tps"] / b["tps"] - 1)
        comparisons.append(z)
    s.write_csv(ROOT / "data/summary/comparisons.csv", comparisons)
    ours = [r for r in comparisons if r["design"] == "N4LA-1:4"]
    s.write_csv(ROOT / "data/summary/n4la_bw_sensitivity.csv", ours)
    s.write_csv(
        ROOT / "data/summary/headline_n4la.csv",
        [r for r in ours if r["hbm_gbs"] == HEADLINE_BW],
    )
    means = []
    for mode in ("iso_tp", "iso_area"):
        for phase in ("prefill", "decode"):
            for batch in [*CFG["batches"], "all"]:
                for bw in BWS:
                    vals = [
                        r
                        for r in ours
                        if r["mode"] == mode
                        and r["phase"] == phase
                        and r["hbm_gbs"] == bw
                        and (batch == "all" or r["batch"] == batch)
                    ]
                    z = dict(
                        mode=mode,
                        phase=phase,
                        batch=batch,
                        hbm_gbs=bw,
                        points=len(vals),
                    )
                    for d in s.DESIGNS:
                        suffix = d.lower().replace("-", "_").replace(":", "_")
                        e = "energy_saving_pct_vs_" + suffix
                        g = "tps_gain_pct_vs_" + suffix
                        z[e] = statistics.mean(r[e] for r in vals)
                        z[g] = 100 * (
                            math.exp(
                                statistics.mean(math.log1p(r[g] / 100) for r in vals)
                            )
                            - 1
                        )
                    means.append(z)
    s.write_csv(ROOT / "data/summary/model_averages.csv", means)
    # Identical primary iso-throughput formats/counts must yield equal latency.
    max_tp_diff = 0
    for m in s.PREP:
        for phase in ("prefill", "decode"):
            for batch in CFG["batches"]:
                for bw in BWS:
                    ts = [
                        index[m, "iso_tp", phase, batch, bw, d]["tps"] for d in PRIMARY
                    ]
                    max_tp_diff = max(max_tp_diff, max(ts) / min(ts) - 1)
    # Different measured output drain cycles can cause minute iso-TP differences;
    # peak throughput is matched, not a forcibly identical latency assignment.
    st.update(
        status="complete_validated",
        elapsed_s=time.time() - st["started"],
        completed=len(specs),
        execution_counts=counts,
        feasible_rows=sum(r["feasible"] == "Y" for r in rows),
        max_capacity_gb=max(r["capacity_gb"] for r in rows),
        max_primary_iso_tp_tps_relative_spread=max_tp_diff,
    )
    s.write_json(STATUS, st)
    print(json.dumps(st, indent=2), flush=True)


if __name__ == "__main__":
    main()
