"""Independent capacity/traffic/energy checks and publication-facing exports."""

import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("N4LA_OUTPUT_DIR", SOURCE_ROOT)).resolve()
sys.path.insert(0, str(SOURCE_ROOT))
import run_study as run  # noqa: E402 -- preserved backend needs the path above

s = run.s


def read(p):
    return [
        {k: s.numeric(v) for k, v in r.items()}
        for r in csv.DictReader((ROOT / p).open())
    ]


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-7), (a, b)


def table(headers, rows):
    return (
        "\n".join(
            [
                "| " + " | ".join(headers) + " |",
                "|" + "|".join("---" for _ in headers) + "|",
            ]
            + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
        )
        + "\n\n"
    )


def main():
    rows = read("data/raw/results.csv")
    comp = read("data/summary/comparisons.csv")
    means = read("data/summary/model_averages.csv")
    assert len(rows) == 5400 and len(comp) == 5400
    ix = {
        (r["model"], r["mode"], r["phase"], r["batch"], r["hbm_gbs"], r["design"]): r
        for r in rows
    }
    assert len(ix) == len(rows)
    for r in rows:
        p = s.PREP[r["model"]]
        b = r["batch"]
        tokens = b * (4096 if r["phase"] == "prefill" else 1024)
        # Independent BF16 KV traffic reference: explicit causal 64-query tiles
        # in prefill; a growing old prefix in each autoregressive decode step.
        kv_token = 2 * p["attn_layers"] * p["kv_heads"] * p["head_dim"] * 2
        if r["phase"] == "prefill":
            read_pairs = sum(range(64, 4097, 64))
            writes = 4096
        else:
            read_pairs = sum(4096 + j for j in range(1024))
            writes = 1024
        expected_kv = b * kv_token * (read_pairs + writes)
        close(r["dram_kv_mj"], expected_kv * 8 * 4e-9)
        close(r["kv_capacity_gb"], b * 5120 * kv_token / 1e9)
        close(
            r["capacity_gb"],
            sum(
                r[k]
                for k in ("weight_capacity_gb", "kv_capacity_gb", "state_capacity_gb")
            ),
        )
        assert r["capacity_gb"] <= 192 * 2**30 / 1e9 and r["feasible"] == "Y"
        elapsed = sum(r[f] for f in s.CRITICAL)
        close(r["energy_per_token_mj"], sum(r[f] for f in s.ENERGY) / tokens)
        close(
            r["dram_mj"],
            sum(r[f] for f in ("dram_weight_mj", "dram_kv_mj", "dram_other_mj")),
        )
        close(r["dram_mj"], r["dram_bytes"] * 8 * 4e-9)
        close(r["tps"], tokens * 1000 / elapsed)
        close(r["tok_per_j"], 1000 / r["energy_per_token_mj"])
        close(elapsed, r["ttft_ms"] if r["phase"] == "prefill" else 1024 * r["tbt_ms"])
        close(
            sum(r["e_" + k + "_mj_per_token"] for k in run.ENERGY_FIELDS),
            r["energy_per_token_mj"],
        )
        assert elapsed + 1e-5 >= r["dram_bytes"] / r["hbm_gbs"] / 1e6
        assert 0 <= r["utilization"] <= 1.00001
        if r["mode"] == "iso_tp":
            assert r["cores"] == 256
        else:
            assert r["cores"] == run.COUNTS[r["design"]]
            ca = s.BASE_DESIGNS[r["design"]][0] + s.BASE_CONFIG["local_sram_area_mm2"]
            assert r["cores"] * ca <= run.BUDGET + 1e-9
            assert (r["cores"] + 1) * ca > run.BUDGET
    for r in comp:
        own = ix[
            r["model"], r["mode"], r["phase"], r["batch"], r["hbm_gbs"], r["design"]
        ]
        for design in run.CFG["designs"]:
            base = ix[
                r["model"], r["mode"], r["phase"], r["batch"], r["hbm_gbs"], design
            ]
            suf = design.lower().replace("-", "_").replace(":", "_")
            close(
                r["energy_saving_pct_vs_" + suf],
                100 * (1 - own["energy_per_token_mj"] / base["energy_per_token_mj"]),
            )
            close(r["tps_gain_pct_vs_" + suf], 100 * (own["tps"] / base["tps"] - 1))
    # Fresh deterministic replays spanning every model and both phases/modes.
    replay_cases = []
    for m in s.PREP:
        for mode, phase, batch, bw, design in [
            ("iso_tp", "decode", 1, 200, "Dense-Mul"),
            ("iso_area", "prefill", 16, run.HEADLINE_BW, "N4LA-1:4"),
            ("iso_area", "decode", 256, 10000, "N4LA-1:4"),
        ]:
            task = dict(
                model=m,
                design=design,
                mode=mode,
                phase=phase,
                batch=batch,
                in_len=4096,
                out_len=1024,
                hbm_gbs=bw,
                knobs={},
            )
            spec = s.physical_spec(task)
            s.set_physical(spec)
            fresh = s.run.study.run_one(*s.physical_args(spec))
            stored = ix[m, mode, phase, batch, bw, design]
            for k, v in fresh.items():
                if isinstance(v, (int, float)):
                    close(v, stored[k])
                else:
                    assert v == stored[k]
            replay_cases.append(task)
    breakdown = [
        {
            k: r[k]
            for k in (
                "model",
                "design",
                "mode",
                "phase",
                "batch",
                "hbm_gbs",
                "energy_per_token_mj",
                *[f"e_{k}_mj_per_token" for k in run.ENERGY_FIELDS],
            )
        }
        for r in rows
    ]
    s.write_csv(ROOT / "data/summary/energy_breakdown.csv", breakdown)
    s.write_csv(
        ROOT / "data/summary/headline_energy_breakdown.csv",
        [r for r in breakdown if r["hbm_gbs"] == run.HEADLINE_BW],
    )
    roof = []
    for r in rows:
        if r["batch"] != 1 or r["phase"] != "decode":
            continue
        lower = r["dram_bytes"] / r["hbm_gbs"] / 1e6 / 1024
        roof.append(
            dict(
                model=r["model"],
                design=r["design"],
                mode=r["mode"],
                hbm_gbs=r["hbm_gbs"],
                tbt_ms=r["tbt_ms"],
                actual_traffic_hbm_service_lower_bound_ms=lower,
                tbt_over_hbm_service_lower_bound=r["tbt_ms"] / lower,
            )
        )
    s.write_csv(ROOT / "validation/b1_decode_roofline.csv", roof)
    area = [
        dict(
            design=d,
            cores_iso_tp=256,
            cores_iso_area=run.COUNTS[d],
            core_area_mm2=s.BASE_DESIGNS[d][0] + s.BASE_CONFIG["local_sram_area_mm2"],
            core_area_budget_mm2=run.BUDGET,
            quantizer_scope=(
                "standalone added"
                if d in run.PRIMARY
                else "inherited format-specific package"
            ),
        )
        for d in run.CFG["designs"]
    ]
    s.write_csv(ROOT / "data/summary/core_area_accounting.csv", area)
    checks = dict(
        status="PASS",
        rows=len(rows),
        comparisons=len(comp),
        replay_cases=replay_cases,
        checks=[
            "BF16 KV capacity",
            "independent prefill/decode KV read+write bytes",
            "4 pJ/bit total DRAM energy",
            "energy component sums",
            "TTFT/TBT/TPS consistency",
            "all baseline comparison ratios",
            "iso-area integer flooring",
            "HBM service roofline lower bound",
            "18 fresh deterministic mapper replays",
        ],
        max_capacity_gb=max(r["capacity_gb"] for r in rows),
        min_free_capacity_gib=min(
            (192 * 2**30 - r["capacity_gb"] * 1e9) / 2**30 for r in rows
        ),
        physical_validation="No new RTL-cycle or tile-PTPX measurement in this rerun; inherited evidence only.",
    )
    s.write_json(ROOT / "validation/validation.json", checks)
    s.write_json(
        ROOT / "config/effective_system.json",
        dict(
            run.CFG,
            core_area_budget_mm2=run.BUDGET,
            iso_area_cores=run.COUNTS,
            scenario_sha256=run.HASH,
            execution_status="complete_validated",
            attention_engine_area_mm2=s.CARD["attention_area_mm2"],
            l2_profile=s.CARD["l2"],
            source="run_study.py runtime overrides; other inherited configs are not authoritative",
        ),
    )
    doc = [
        "# HBM3 192 GiB / BF16 KV / 4k–1k system results\n\n",
        "This is a bounded analytical estimate, not a measured accelerator. "
        "Six models, three designs (Dense-Mul, Dense-SA, N4LA-1:4), B=1/4/16/64/256, prefill and decode separately. "
        "Headline BW is 6553.6 GB/s; all bandwidths are aggregate card read+write payload rates. "
        "BW grid: "
        + ", ".join(str(b / 1000) for b in run.BWS)
        + " TB/s. DRAM energy is fixed at 4 pJ/accessed bit.\n\n",
        "192 GiB is modeled as eight 24 GiB HBM3 stacks; the 6.4 Gb/s/pin × 1024-bit peak gives "
        "6.5536 TB/s. No sustained-bandwidth efficiency or memory-controller idle power is assumed. "
        "Higher BW points are independent sensitivity scenarios, not claims for this eight-stack package.\n\n",
        "All linear and attention operators execute in dependency order. Within a linear operator, "
        "double buffering uses max(compute,L2,HBM), finite tile fill/drain, explicit DMA/first-byte startup "
        "and the existing 10% unhidden linear-work assumption. Fixed-batch execution; no continuous batching.\n\n",
        "Iso-throughput here matches peak lane-product throughput (256 cores per design), not "
        "end-to-end operator latency. Measured RTL drain cycles are retained: Dense-Mul 9, Dense-SA 5, "
        "N4LA 4 cycles per K tile. Across this grid, primary iso-TP throughput differs by up to 5.12%. "
        "Do not state that TTFT/TBT are identical in the paper. This is not an iso-delivered-TPS comparison.\n\n",
        "Common engine: BF16 dot operands / FP32 accumulation, 32.768 TOPS arithmetic peak; "
        "softmax and recurrent scan retain inherited proxies. KV storage is genuinely BF16, "
        "with 2 bytes/element and no quantization-scale bytes. Shared L2 is 16 MiB, 128 banks; "
        "local SRAM is 50.8125 KiB/core. Nominal L2 leakage is the 300 K CACTI profile.\n\n",
        "## Area accounting\n\n",
        table(
            ["Design", "Iso-TP cores", "Iso-area cores", "Core mm²"],
            [
                [r["design"], 256, r["cores_iso_area"], f"{r['core_area_mm2']:.9f}"]
                for r in area
            ],
        ),
        "Primary designs include DC compute top + local SRAM + separately synthesized output quantizer. "
        "N4LA flooring: floor(256 × 0.255107332 / 0.196141332) = 332. "
        "The added quantizer uses an explicitly approximate 0.0503 mW dynamic proxy; "
        "separate leakage/stalls are not characterized. Only Dense-Mul, Dense-SA and N4LA are compared.\n\n",
    ]
    ci = {
        (r["model"], r["mode"], r["phase"], r["batch"], r["hbm_gbs"], r["design"]): r
        for r in comp
    }
    for mode, label in [
        ("iso_tp", "Iso-throughput energy/token reduction"),
        ("iso_area", "Iso-core-area TPS gain"),
    ]:
        for phase in ("prefill", "decode"):
            doc.append(f"## {label}: {phase}, headline BW\n\n")
            field = "energy_saving_pct_vs_" if mode == "iso_tp" else "tps_gain_pct_vs_"
            tr = []
            for model in run.CFG["models"]:
                cells = []
                for batch in run.CFG["batches"]:
                    r = ci[model, mode, phase, batch, run.HEADLINE_BW, "N4LA-1:4"]
                    cells.append(
                        f"{r[field+'dense_mul']:.2f}% / {r[field+'dense_sa']:.2f}%"
                    )
                tr.append([model, *cells])
            doc.append(
                "Each cell: versus Dense-Mul / versus Dense-SA. Positive means improvement.\n\n"
            )
            doc.append(table(["Model", *[f"B={b}" for b in run.CFG["batches"]]], tr))
    doc.append("## Six-model averages at headline BW\n\n")
    mi = {(r["mode"], r["phase"], r["batch"], r["hbm_gbs"]): r for r in means}
    tr = []
    for batch in run.CFG["batches"]:
        row = [batch]
        for phase in ("prefill", "decode"):
            e = mi["iso_tp", phase, batch, run.HEADLINE_BW]
            g = mi["iso_area", phase, batch, run.HEADLINE_BW]
            row.extend(
                [
                    f"{e['energy_saving_pct_vs_dense_mul']:.2f}%",
                    f"{e['energy_saving_pct_vs_dense_sa']:.2f}%",
                    f"{g['tps_gain_pct_vs_dense_mul']:.2f}%",
                    f"{g['tps_gain_pct_vs_dense_sa']:.2f}%",
                ]
            )
        tr.append(row)
    doc.append(
        table(
            [
                "B",
                "Prefill E↓Mul",
                "Prefill E↓SA",
                "Prefill TPS↑Mul",
                "Prefill TPS↑SA",
                "Decode E↓Mul",
                "Decode E↓SA",
                "Decode TPS↑Mul",
                "Decode TPS↑SA",
            ],
            tr,
        )
    )
    doc.append(
        "Energy saving averages are arithmetic means of per-model reductions; "
        "TPS gains are geometric means of throughput ratios. Models are equally weighted.\n\n"
    )
    doc.append("## Bandwidth sensitivity: six-model mean, B=16\n\n")
    tr = []
    for bw in run.BWS:
        row = [f"{bw/1000:g}"]
        for phase in ("prefill", "decode"):
            e = mi["iso_tp", phase, 16, bw]
            g = mi["iso_area", phase, 16, bw]
            row.extend(
                [
                    f"{e['energy_saving_pct_vs_dense_sa']:.2f}%",
                    f"{g['tps_gain_pct_vs_dense_mul']:.2f}%",
                ]
            )
        tr.append(row)
    doc.append(
        table(
            [
                "BW TB/s",
                "Prefill E↓SA",
                "Prefill TPS↑Mul",
                "Decode E↓SA",
                "Decode TPS↑Mul",
            ],
            tr,
        )
    )
    doc.append(
        "Full per-model/per-batch bandwidth results: `data/summary/n4la_bw_sensitivity.csv`. "
        "Energy breakdowns are in mJ/token: compute (including primary quantizer proxy), local SRAM, "
        "L2, DRAM-weight, DRAM-KV, DRAM-other (state and spill), attention, static. "
        "No DRAM-state traffic is hidden inside KV. Both iso-TP and iso-area breakdowns are exported.\n\n"
    )
    doc.append(
        "## Capacity and verification\n\n"
        + f"All {len(rows):,} rows fit; maximum resident requirement "
        f"{checks['max_capacity_gb']:.3f} GB; minimum free capacity {checks['min_free_capacity_gib']:.3f} GiB. "
        "Unmeasured allocator/workspace overhead is not included. Independent accounting and 18 fresh mapper "
        "replays passed; this is not a new RTL or measured-card validation.\n\n"
    )
    doc.append(
        "## Limitations\n\n"
        + "\n".join("- " + x for x in run.CFG["limitations"])
        + "\n\n"
    )
    doc.append(
        "## Reproduce\n\n`python reproduce.py full` then `python reproduce.py report` (from the release root). "
        "Only these entrypoints define this scenario; copied legacy configs/scripts are inherited references, "
        "not alternative entrypoints. `config/scenario.json` is the authoritative runtime override. "
        "Old FP8/BF16-attention datasets are preserved unchanged.\n"
    )
    (ROOT / "REPORT.md").write_text("".join(doc))
    # Include every Python component, including workflow and optional rendering.
    source_paths = set(SOURCE_ROOT.rglob("*.py"))
    source_paths.update(
        path
        for folder in ("bounded", "inputs", "config")
        for path in (SOURCE_ROOT / folder).rglob("*")
    )
    hashes = {
        str(path.relative_to(SOURCE_ROOT)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(source_paths)
        if path.is_file() and "__pycache__" not in path.parts
    }
    hashes["generated_results.csv"] = hashlib.sha256(
        (ROOT / "data/raw/results.csv").read_bytes()
    ).hexdigest()
    s.write_json(ROOT / "validation/source_manifest.json", hashes)
    print(json.dumps(checks, indent=2))
    try:
        plots(rows, means)
    except ImportError as e:
        raise RuntimeError("Install requirements-figures.txt to generate plots") from e


def plots(rows, means):
    """Retain the report API while passing plotting dependencies explicitly."""
    from report_figures import render_figures

    render_figures(rows, means, output=ROOT, study=run, read_table=read)


if __name__ == "__main__":
    main()
