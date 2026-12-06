"""CLI orchestration for fresh simulation, reporting and reference checks."""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

from .reference_checks import verify

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not __debug__:
        raise RuntimeError(
            "Validation requires assertions: run without Python optimization."
        )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["smoke", "full", "report", "verify"])
    p.add_argument("--output", type=Path, default=ROOT / "results/full")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse only checkpoints from the same current code/input fingerprint",
    )
    args = p.parse_args()
    output = args.output.resolve()
    if args.workers < 1:
        p.error("--workers must be positive")
    args.workers = min(
        args.workers,
        (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        ),
    )
    assert output != ROOT and ROOT / "simulator" not in [
        output,
        *output.parents,
    ], "Choose a separate output directory"
    if args.mode == "verify":
        with (output / "data/raw/results.csv").open(newline="") as f:
            count = sum(1 for _ in csv.DictReader(f))
        assert count in (48, 5400), count
        verify(output, count)
        return
    if (
        args.mode in ("smoke", "full")
        and output.exists()
        and any(output.iterdir())
        and not args.resume
    ):
        p.error(
            "Output directory is not empty. Use a new path, or --resume for same-input checkpoints."
        )
    if args.mode == "report" and not (output / "data/raw/results.csv").exists():
        p.error("Run full first; report requires the generated 5,400-row table.")
    os.environ.update(
        N4LA_OUTPUT_DIR=str(output),
        N4LA_WORKERS=str(args.workers),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    sys.path.insert(0, str(ROOT / "simulator"))
    import run_study as run

    if (
        args.mode in ("smoke", "full")
        and args.resume
        and (output / "validation/execution.json").exists()
    ):
        previous = json.loads((output / "validation/execution.json").read_text())
        if previous["mode"] != args.mode:
            p.error("Resume requires the same run mode. Choose a new output directory.")
        if previous["scenario_fingerprint"] != run.HASH:
            p.error(
                "Code or inputs changed. Choose a new output directory for a fresh run."
            )
    if args.mode == "report":
        import validate_and_report

        validate_and_report.main()
        verify(output, 5400)
        return
    for folder in (
        "data/raw",
        "data/summary",
        "data/checkpoints",
        "validation",
        "config",
    ):
        (output / folder).mkdir(parents=True, exist_ok=True)
    started = time.time()
    state = dict(
        mode=args.mode,
        pid=os.getpid(),
        started_unix=started,
        workers=args.workers,
        scenario_fingerprint=run.HASH,
        weight_downloads=False,
        gpu_required=False,
    )
    (output / "validation/execution.json").write_text(
        json.dumps(state, indent=2) + "\n"
    )
    if args.mode == "full":
        run.main()
        verify(output, 5400)
    else:
        run.CACHE.mkdir(parents=True, exist_ok=True)
        tasks = [
            dict(
                model=m,
                design=d,
                mode=mode,
                phase=phase,
                batch=batch,
                in_len=4096,
                out_len=1024,
                hbm_gbs=run.HEADLINE_BW,
                knobs={},
            )
            for m in ("Qwen3-8B", "Nemotron-Nano-9B")
            for d in run.PRIMARY
            for mode in ("iso_tp", "iso_area")
            for phase in ("prefill", "decode")
            for batch in (1, 16)
        ]
        specs = {
            run.s.normalize(run.s.physical_spec(t)): run.s.physical_spec(t)
            for t in tasks
        }
        for spec in specs.values():
            run.fresh(spec)
        run.s.write_csv(
            output / "data/raw/results.csv", [run.raw_row(t) for t in tasks]
        )
        verify(output, 48)
    state.update(status="complete", elapsed_s=time.time() - started)
    (output / "validation/execution.json").write_text(
        json.dumps(state, indent=2) + "\n"
    )
