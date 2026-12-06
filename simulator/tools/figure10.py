"""Recompute Figure 10 headline points using the archived simulator."""

import multiprocessing
import os
import statistics
import sys
from itertools import product

from reproduce_hardware import (
    BASELINE,
    ROOT,
    TARGET,
    comparison,
    print_table,
    write_csv,
    write_json,
)

# Printed Figure 10(a,b) means and Section VI-F Dense-SA comparison.
ENERGY = {"prefill": (20.5, 23.0, 23.1), "decode": (2.5, 2.6, 4.5)}
THROUGHPUT = {"prefill": (22.2, 22.1, 22.6), "decode": (0.7, 0.6, 8.1)}
BATCHES = (1, 16, 256)


def summarize(rows):
    points = {
        (r["model"], r["design"], r["mode"], r["phase"], r["batch"]): r for r in rows
    }
    models = sorted({r["model"] for r in rows})

    def check(mode, phase, batch, baseline, expected):
        energy = mode == "iso_tp"
        field = "energy_per_token_mj" if energy else "tps"
        ratios = [
            points[model, TARGET, mode, phase, batch][field]
            / points[model, baseline, mode, phase, batch][field]
            for model in models
        ]
        if energy:
            value = 100 * (1 - statistics.mean(ratios))
            metric = "energy reduction"
        else:
            value = 100 * (statistics.geometric_mean(ratios) - 1)
            metric = "throughput gain"
        return comparison(
            f"{phase} B={batch} {metric} vs {baseline}", value, expected, "%"
        )

    checks = [
        check(mode, phase, batch, BASELINE, expected)
        for mode, paper in (("iso_tp", ENERGY), ("iso_area", THROUGHPUT))
        for phase, values in paper.items()
        for batch, expected in zip(BATCHES, values)
    ]
    checks.append(check("iso_tp", "prefill", 16, "Dense-SA", 19.3))
    return checks


def run_figure10(output, workers, *, raw=False):
    os.environ["N4LA_OUTPUT_DIR"] = str(output.resolve())
    sys.path.insert(0, str(ROOT))
    import run_study as run

    run.CACHE.mkdir(parents=True)
    tasks = [
        dict(
            model=model,
            design=design,
            mode=mode,
            phase=phase,
            batch=batch,
            in_len=run.CFG["input_tokens"],
            out_len=run.CFG["output_tokens"],
            hbm_gbs=run.HEADLINE_BW,
            knobs={},
        )
        for model, design, mode, phase, batch in product(
            run.s.PREP,
            run.PRIMARY,
            ("iso_tp", "iso_area"),
            ("prefill", "decode"),
            BATCHES,
        )
    ]
    specs = {}
    for task in tasks:
        spec = run.s.physical_spec(task)
        specs[run.s.normalize(spec)] = spec
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        counts = pool.map(run.fresh, specs.values(), chunksize=4)
    if any(count != "fresh" for count in counts):
        raise RuntimeError("Figure 10 requires fresh analytical points")
    rows = [run.raw_row(task) for task in tasks]
    checks = summarize(rows)
    matches = sum(check["matches_paper_rounding"] for check in checks)
    write_csv(output / "figure10.csv", rows)
    write_json(
        output / "figure10_checks.json",
        {
            "rows": len(rows),
            "fresh_physical_points": len(specs),
            "matched_printed_precision": matches,
            "scenario": run.CFG,
            "checks": checks,
        },
    )
    print(f"\nFigure 10  |  N4LA-1:4 system results ({len(rows)} cases)")
    values = iter(f"{row['recalculated']:.3f}" for row in checks)
    print_table(
        ("Metric vs Dense-Mul (%)", *(f"B={batch}" for batch in BATCHES)),
        [
            (f"{phase.title()} {metric}", *(next(values) for _ in BATCHES))
            for metric in ("energy saved", "throughput gain")
            for phase in ("prefill", "decode")
        ],
    )
    print(f"Prefill energy saved vs Dense-SA (B=16): {next(values)}%")
    if raw:
        print("\nFigure 10 | Per-case system results")
        print_table(
            ("Model", "Design", "Mode", "Phase", "Batch", "Tokens/s", "mJ/token"),
            [
                (
                    row["model"],
                    row["design"],
                    row["mode"],
                    row["phase"],
                    str(row["batch"]),
                    f"{row['tps']:.2f}",
                    f"{row['energy_per_token_mj']:.6f}",
                )
                for row in rows
            ],
            left=4,
        )
    if matches != len(checks):
        raise RuntimeError("Figure 10 checks differ from the printed values")
