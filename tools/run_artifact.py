#!/usr/bin/env python3
"""Interactive N4LA artifact launcher with an incremental JSON report."""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from artifact_catalog import CUSTOM_CHOICES, MODELS, ROOT, custom_jobs, quick_jobs
from artifact_check import check, display
from artifact_environment import run_setup
from artifact_report import collect, read_json, save_report, show
from artifact_setup import SetupUnavailable, gpu_settings
from artifact_ui import LineUI, TerminalUI, format_estimate

REPORT = "run.json"


def selections(ui, report, *, plan_only=False):
    ui.section("Select")
    options = ("Quick · Qwen3-8B NVFP4 PPL", "Custom · choose paper results")
    if not plan_only:
        options += ("View previous results",)
    recommended = report["recommended"]
    if recommended:
        name = "Quick GPU PPL" if recommended == "quick" else "offline Figures 8 and 10"
        options += (f"Recommended on this machine · {name}",)
    default = str(len(options)) if recommended else "2"
    options += ("Inspect this machine and experiment recommendations",)
    (mode,) = ui.choose("Run mode", options, default=default)
    if mode == len(options):
        return "inspect", []
    if recommended and mode == len(options) - 1:
        return (
            ("quick", quick_jobs())
            if recommended == "quick"
            else ("review", custom_jobs((1, 2)))
        )
    if mode == 1:
        return "quick", quick_jobs()
    if mode == 3 and not plan_only:
        return "view", []
    ui.say("\nChoose the paper results to reproduce.")
    picked = ui.choose("Paper results", CUSTOM_CHOICES, multiple=True)
    models, methods = (), ()
    if 4 in picked:
        ui.say("\nTable I models")
        indexes = ui.choose(
            "Table I models",
            [m[1] for m in MODELS],
            multiple=True,
            default="all",
        )
        models = [MODELS[index - 1] for index in indexes]
        ui.say("\nTable I methods")
        pair = ("nvfp4", "spr")
        indexes = ui.choose(
            "Table I methods",
            ("NVFP4", "SPR-1:4"),
            multiple=True,
            default="all",
        )
        methods = [pair[index - 1] for index in indexes]
    reasoning_smoke = False
    if 5 in picked:
        (mode,) = ui.choose(
            "Reasoning coverage",
            ("First two questions per task", "Full Table III"),
            default="1",
        )
        reasoning_smoke = mode == 1
    return "custom", custom_jobs(
        picked, models, methods, reasoning_smoke=reasoning_smoke
    )


def preview(jobs, ui):
    ui.section("Plan")
    ui.say("Execution plan")
    for job in jobs:
        hardware = (
            f"{job.gpus} B200{'s' if job.gpus > 1 else ''}" if job.gpus else "CPU"
        )
        ui.say(f"  {job.label}: {format_estimate(job.seconds)} ({hardware})")
        for stage, seconds in job.details:
            ui.say(f"    {stage}: {format_estimate(seconds)}")
        if job.timing_note:
            ui.say(f"    {job.timing_note}")
    ui.say(
        f"Estimated sequential total: {format_estimate(sum(job.seconds for job in jobs))}"
    )
    if any(job.gpus for job in jobs):
        ui.say(
            "GPU estimates use recorded B200 runs. One-time downloads, installation and GPU waiting are extra."
        )
        ui.say(
            "Missing pinned originals and evaluation inputs are downloaded and verified automatically."
        )


def start_report(path, mode, jobs, settings):
    return {
        "schema": 1,
        "status": "running",
        "mode": mode,
        "work_dir": str(path),
        "started": datetime.now().astimezone().isoformat(),
        "estimated_seconds": sum(job.seconds for job in jobs),
        "settings": settings,
        "jobs": [
            {
                "id": j.key,
                "label": j.label,
                "kind": j.kind,
                "status": "pending",
                "estimated_seconds": j.seconds,
                "gpus": j.gpus,
                "output_dir": str(path / j.key),
                "data": {},
            }
            for j in jobs
        ],
    }


def stop_child(child):
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        if child.poll() is not None:
            return
        try:
            os.killpg(child.pid, sig)
            child.wait(timeout=15)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def run_child(command, log_path, snapshot, ui, report, row, started):
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env.pop("N4LA_PAPER_CONFIG", None)
    with log_path.open("w") as writer, log_path.open(errors="replace") as reader:
        child = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=writer,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        next_snapshot = time.monotonic()
        try:
            ui.begin_job()
            ui.progress(report, row, 0)
            while child.poll() is None:
                try:
                    child.wait(timeout=ui.poll_interval)
                except subprocess.TimeoutExpired:
                    pass
                for line in reader:
                    ui.child_line(line.rstrip())
                now = time.monotonic()
                if now >= next_snapshot:
                    snapshot()
                    next_snapshot = now + 15
                if child.poll() is None:
                    ui.progress(report, row, now - started)
            return child.returncode
        except KeyboardInterrupt:
            ui.say("Stopping the active job and saving available results…")
            ui.refresh()
            raise
        finally:
            stop_child(child)


def execute(path, mode, jobs, settings, ui):
    ui.section("Run")
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Select an empty work directory: {path}")
    output = path / REPORT
    report = start_report(path, mode, jobs, settings)
    save_report(output, report)
    ui.say(f"Run report: {output}")
    for job, row in zip(jobs, report["jobs"], strict=True):
        directory = Path(row["output_dir"])
        log = path / f"{job.key}.log"
        python = settings["python"] if job.gpus else sys.executable
        command = job.command(python, directory, settings)
        row.update(status="running", log=str(log), command=command)
        started = time.monotonic()
        ui.say(f"\n{job.label}\n$ {shlex.join(command)}")

        def snapshot():
            row["data"] = collect(directory, job.kind)
            row["elapsed_seconds"] = round(time.monotonic() - started, 2)
            save_report(output, report)

        try:
            snapshot()
            code = run_child(command, log, snapshot, ui, report, row, started)
            if code != 0:
                raise RuntimeError(f"Runner exited with status {code}; see {log}")
            snapshot()
            if not row["data"].get("rows"):
                raise RuntimeError(
                    f"Runner finished without a numerical summary; see {log}"
                )
            row["status"] = "complete"
        except KeyboardInterrupt:
            row["status"] = "interrupted"
            report["status"] = "interrupted"
            break
        except (OSError, ValueError, RuntimeError) as error:
            row.update(status="failed", error=str(error))
            report["status"] = "failed"
            break
        finally:
            snapshot()
    else:
        report["status"] = "complete"
    report["finished"] = datetime.now().astimezone().isoformat()
    save_report(output, report)
    ui.section("Results")
    show(report, emit=ui.say)
    return {"complete": 0, "failed": 1, "interrupted": 130}[report["status"]]


def show_saved(path, ui):
    if path.is_dir():
        path = path / REPORT
    report = read_json(path)
    if not report or report.get("schema") != 1:
        raise ValueError(f"Invalid or missing artifact report: {path}")
    for job in report["jobs"]:
        if job["status"] in ("running", "interrupted", "failed"):
            directory = path.resolve().parent / job["id"]
            if directory.is_dir():
                latest = collect(directory, job["kind"])
                if latest.get("rows") or not job.get("data", {}).get("rows"):
                    job["data"] = latest
    ui.section("Results")
    show(report, emit=ui.say)


def previous_results(ui):
    latest = max(
        (ROOT / "results").glob("*/run.json"),
        key=lambda path: path.stat().st_mtime_ns,
        default=None,
    )
    default = str(latest.parent) if latest else ""
    while True:
        value = ui.ask("Previous run directory or run.json (q to cancel)", default)
        if value.lower() == "q":
            raise KeyboardInterrupt
        if value:
            try:
                show_saved(Path(value).expanduser(), ui)
                return
            except (OSError, ValueError) as error:
                ui.say(error)
        else:
            ui.say("Enter a saved run path.")


def interrupt(*_):
    raise KeyboardInterrupt


def workflow(args, ui):
    try:
        if args.check:
            report = check(args.work_dir)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                display(report, ui.say)
            return 0
        if args.setup:
            return run_setup(ui, args.work_dir, run_child)
        if args.show:
            show_saved(args.show.expanduser(), ui)
            return 0
        if args.review:
            jobs = custom_jobs((1, 2))
            preview(jobs, ui)
            output = args.work_dir or (
                ROOT / "results" / datetime.now().strftime("review-%Y%m%d-%H%M%S")
            )
            return execute(output.expanduser().resolve(), "review", jobs, {}, ui)
        report = check(args.work_dir)
        while True:
            profile, jobs = selections(ui, report, plan_only=args.plan)
            if profile == "inspect":
                ui.section("Plan")
                display(report, ui.say)
                ui.review()
                continue
            if profile == "view":
                previous_results(ui)
                return 0
            preview(jobs, ui)
            if args.plan:
                return 0
            ui.review()
            ui.section("Setup")
            count = max(job.gpus for job in jobs)
            try:
                settings = (
                    gpu_settings(ui, count, any(j.kind == "reasoning" for j in jobs))
                    if count
                    else {}
                )
            except SetupUnavailable as error:
                ui.say(error)
                if ui.ask("Return to the experiment menu? [Y/n]", "y").lower() in (
                    "y",
                    "yes",
                ):
                    continue
                return 1
            default = (
                ROOT / "results" / datetime.now().strftime("artifact-%Y%m%d-%H%M%S")
            )
            if args.work_dir:
                path = args.work_dir.expanduser().resolve()
            else:
                while True:
                    selection = ui.ask(
                        "Run output directory (q to cancel)", str(default)
                    )
                    if selection.lower() == "q":
                        raise KeyboardInterrupt
                    path = Path(selection).expanduser().resolve()
                    if not path.exists() or (path.is_dir() and not any(path.iterdir())):
                        break
                    ui.say("Select a new or empty output directory.")
            if ui.ask("Start this run? [y/N]", "n").lower() not in ("y", "yes"):
                return 0
            return execute(path, profile, jobs, settings, ui)
    except (KeyboardInterrupt, EOFError):
        ui.error("Run cancelled.")
        return 130
    except (OSError, ValueError) as error:
        ui.error(f"ERROR: {error}")
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--setup", action="store_true", help="Open the environment setup wizard"
    )
    mode.add_argument(
        "--review",
        action="store_true",
        help="Reproduce Figures 8 and 10 offline on CPU without prompts",
    )
    mode.add_argument(
        "--plan", action="store_true", help="Choose experiments and show estimates"
    )
    mode.add_argument(
        "--show", type=Path, help="Display a previous run directory or run.json"
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Inspect this machine and recommend experiments offline",
    )
    parser.add_argument("--json", action="store_true", help="Print --check as JSON")
    parser.add_argument(
        "--work-dir", type=Path, help="Output directory for the interactive run"
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Use line prompts instead of the fixed screen",
    )
    args = parser.parse_args()
    if args.json and not args.check:
        parser.error("--json requires --check")
    signal.signal(signal.SIGTERM, interrupt)
    if (
        args.plain
        or args.review
        or args.check
        or not sys.stdin.isatty()
        or not sys.stdout.isatty()
        or os.getenv("TERM") in (None, "dumb")
    ):
        return workflow(args, LineUI())
    try:
        import curses

        curses.setupterm()
    except (ImportError, RuntimeError):
        return workflow(args, LineUI())
    except curses.error:
        return workflow(args, LineUI())

    def fixed_screen(screen):
        ui = TerminalUI(
            screen, curses, "Environment Setup" if args.setup else "Artifact Runner"
        )
        status = workflow(args, ui)
        if status != 130 or ui.current == "Results":
            try:
                ui.finish()
            except KeyboardInterrupt:
                pass
        return status

    return curses.wrapper(fixed_screen)


if __name__ == "__main__":
    raise SystemExit(main())
