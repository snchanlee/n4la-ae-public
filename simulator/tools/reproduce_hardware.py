#!/usr/bin/env python3
"""Recalculate Figure 8 totals and Figure 10 headline values."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "simulator"
PPA = ROOT / "inputs/hardware/final_ppa_5bucket_fraction.csv"
FREQUENCY_HZ = 500_000_000
LANE_PRODUCTS_PER_CYCLE = 1024
CORE_TOPS = LANE_PRODUCTS_PER_CYCLE * FREQUENCY_HZ * 2 / 1e12
VARIANTS = {
    "Dense-Mult": "Dense-Mul",
    "Dense-SA": "Dense-SA",
    "MicroScopiQ-A4": "MSQ-A4",
    "MicroScopiQ-A8": "MSQ-A8",
    "M2XFP": "M2XFP",
    "NV-M2XFP": "NV-M2XFP",
    "SMS-1:2": "N4LA-1:2",
    "SMS-1:4": "N4LA-1:4",
    "SMS-1:8": "N4LA-1:8",
    "SMS-1:16": "N4LA-1:16",
}
TARGET = "N4LA-1:4"
BASELINE = "Dense-Mul"


def load_ppa():
    with PPA.open(newline="") as source:
        rows = {
            VARIANTS[row["variant"]]: (
                float(row["area_mm2"]),
                float(row["dynamic_power_mw"]),
            )
            for row in csv.DictReader(source)
        }
    return {design: rows[design] for design in VARIANTS.values()}


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def print_table(columns, rows, left=1):
    cells = [tuple(columns), *rows]
    widths = [max(map(len, column)) for column in zip(*cells)]
    for index, row in enumerate(cells):
        print(
            "  ".join(
                value.ljust(width) if col < left else value.rjust(width)
                for col, (value, width) in enumerate(zip(row, widths))
            ).rstrip(),
            flush=True,
        )
        if index == 0:
            print("  ".join("-" * width for width in widths), flush=True)


def comparison(metric, value, paper, unit, places=1):
    return {
        "metric": metric,
        "recalculated": value,
        "paper": paper,
        "unit": unit,
        "difference": value - paper,
        "relative_error_percent": 100 * abs(value - paper) / abs(paper),
        "matches_paper_rounding": round(value, places) == paper,
    }


def figure8(output):
    ppa = load_ppa()
    base_area, base_power = ppa[BASELINE]
    rows = [
        {
            "design": design,
            "area_mm2": area,
            "dynamic_power_mw": power,
            "peak_tops": CORE_TOPS,
            "tops_per_mm2": CORE_TOPS / area,
            "tops_per_w": CORE_TOPS / (power / 1000),
            "normalized_tops_per_mm2": base_area / area,
            "normalized_tops_per_w": base_power / power,
        }
        for design, (area, power) in ppa.items()
    ]
    area, power = ppa[TARGET]
    checks = [
        comparison("N4LA compute area", area, 0.0918, "mm2", 4),
        comparison("N4LA compute power", power, 37.5, "mW"),
    ]
    for base, (area_reduction, power_reduction, area_eff, power_eff) in {
        BASELINE: (39.3, 52.6, 1.65, 2.11),
        "Dense-SA": (40.0, 47.8, 1.67, 1.92),
        "M2XFP": (None, None, 2.30, 1.82),
    }.items():
        other_area, other_power = ppa[base]
        if area_reduction is not None:
            checks.extend(
                [
                    comparison(
                        f"Area reduction vs {base}",
                        100 * (1 - area / other_area),
                        area_reduction,
                        "%",
                    ),
                    comparison(
                        f"Power reduction vs {base}",
                        100 * (1 - power / other_power),
                        power_reduction,
                        "%",
                    ),
                ]
            )
        checks.extend(
            [
                comparison(
                    f"TOPS/mm2 ratio vs {base}", other_area / area, area_eff, "ratio", 2
                ),
                comparison(
                    f"TOPS/W ratio vs {base}",
                    other_power / power,
                    power_eff,
                    "ratio",
                    2,
                ),
            ]
        )
    write_csv(output / "figure8.csv", rows)
    write_json(
        output / "figure8_checks.json",
        {
            "input": str(PPA.relative_to(ROOT.parent)),
            "input_sha256": hashlib.sha256(PPA.read_bytes()).hexdigest(),
            "frequency_hz": FREQUENCY_HZ,
            "lane_products_per_cycle": LANE_PRODUCTS_PER_CYCLE,
            "peak_tops_per_core": CORE_TOPS,
            "matched_printed_precision": sum(
                row["matches_paper_rounding"] for row in checks
            ),
            "checks": checks,
        },
    )
    print(f"Figure 8  |  Compute results ({len(rows)} designs)")
    print_table(
        ("Design", "Area (mm2)", "Power (mW)", "TOPS/mm2", "TOPS/W"),
        [
            (
                r["design"],
                f"{r['area_mm2']:.6f}",
                f"{r['dynamic_power_mw']:.6f}",
                f"{r['tops_per_mm2']:.6f}",
                f"{r['tops_per_w']:.6f}",
            )
            for r in rows
        ],
    )
    if any(not check["matches_paper_rounding"] for check in checks):
        raise RuntimeError("Figure 8 checks differ from the printed values")
    return rows


def plot_figure8(output, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    labels = [r["design"] for r in rows]
    for ax, (key, title) in zip(
        axes.flat,
        (
            ("area_mm2", "Compute area (mm²)"),
            ("dynamic_power_mw", "Compute dynamic power (mW)"),
            ("normalized_tops_per_mm2", "TOPS/mm² (normalized to Dense-Mul)"),
            ("normalized_tops_per_w", "TOPS/W (normalized to Dense-Mul)"),
        ),
    ):
        ax.bar(
            labels,
            [r[key] for r in rows],
            color=["#005e73" if label == TARGET else "#727c89" for label in labels],
        )
        ax.set_ylabel(title)
        ax.tick_params(axis="x", labelrotation=40)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "figure8_totals.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("figure8", "figure10", "all"))
    parser.add_argument(
        "--output", required=True, type=Path, help="new or empty directory"
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Maximum number of CPU system workers"
    )
    parser.add_argument(
        "--plot", action="store_true", help="plot Figure 8 totals with Matplotlib"
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="also print all Figure 10 per-case model outputs",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.workers = min(
        args.workers,
        (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        ),
    )
    if args.raw and args.mode == "figure8":
        parser.error("--raw requires figure10 or all")
    if args.plot and args.mode == "figure10":
        parser.error("--plot requires figure8 or all")
    if args.output.exists() and (
        not args.output.is_dir() or any(args.output.iterdir())
    ):
        parser.error("--output must be a new or empty directory")
    if args.plot:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            parser.error("--plot requires Matplotlib (see requirements-figures.txt)")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode in ("figure8", "all"):
        rows = figure8(args.output)
        if args.plot:
            plot_figure8(args.output, rows)
    if args.mode in ("figure10", "all"):
        from figure10 import run_figure10

        run_figure10(args.output, args.workers, raw=args.raw)


if __name__ == "__main__":
    main()
