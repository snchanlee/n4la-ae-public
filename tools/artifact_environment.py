"""Environment-only workflow for the artifact's guided terminal launcher."""

import os
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path

from artifact_catalog import MODELS, ROOT
from artifact_check import check, display
from artifact_discovery import choose_existing, discover
from artifact_report import read_json, save_report
from artifact_setup import LATEST, credentials, default_cache, selected_python


def paths(report):
    try:
        return read_json(report)
    except OSError:
        return {}


def select_profile(ui):
    (profile,) = ui.choose(
        "Which experiment will use this environment?",
        ("Quick PPL", "Table I · full quality", "Table III · reasoning"),
        default="1",
    )
    if profile == 1:
        return "Quick PPL", ["--config", str(ROOT / "configs/quick.json")], False
    if profile == 3:
        return (
            "Table III reasoning",
            ["--config", str(ROOT / "configs/reasoning-full.json")],
            True,
        )
    indexes = ui.choose(
        "Table I models", [m[1] for m in MODELS], multiple=True, default="all"
    )
    methods = ("nvfp4", "spr")
    modes = ui.choose(
        "Table I methods", ("NVFP4", "SPR-1:4"), multiple=True, default="all"
    )
    return (
        "Table I full quality",
        [
            "--profile",
            "full",
            "--scope",
            "quality",
            "--models",
            ",".join(MODELS[i - 1][0] for i in indexes),
            "--methods",
            ",".join(methods[i - 1] for i in modes),
        ],
        False,
    )


def result_details(directory, action):
    if action == "check":
        data = read_json(directory / "setup.log")
        return data.get("environment", {})
    return {
        group: value
        for group in ("quality", "math", "lighteval", "gsm8k")
        if (value := read_json(directory / "preparation" / f"runtime-{group}.json"))
    }


def run_setup(ui, work_dir, run_child):
    ui.section("Select")
    (pick,) = ui.choose(
        "Environment setup",
        (
            "Check host and Python",
            "Prepare Python environments",
            "Prepare Python, models and inputs",
            "Fast check · experiments for this machine",
        ),
        default="4",
    )
    if pick == 4:
        ui.section("Results")
        display(check(work_dir), ui.say)
        return 0
    action = ("check", "prepare-env", "prepare-only")[pick - 1]
    action_label = ("Host check", "Python preparation", "Python and input preparation")[
        pick - 1
    ]
    profile, flags, reasoning = (
        select_profile(ui)
        if pick != 1
        else (
            "Quick host check",
            [
                "--config",
                str(ROOT / "configs/quick.json"),
            ],
            False,
        )
    )
    ui.section("Plan")
    ui.say(action_label)
    ui.say(profile)
    ui.say("")
    ui.say("This setup step does not allocate a GPU or run evaluation.")
    if action == "prepare-only":
        ui.say("Missing pinned models and inputs are downloaded and verified.")
    if action != "check":
        ui.say("Installation and download time depend on the host and cache.")
    ui.review()
    ui.section("Setup")
    previous = paths(LATEST)
    ui.say("Detecting installed Python environments…")
    ui.refresh()
    environments = discover(previous)
    ui.say(f"Found {len(environments)} Python 3.11 interpreter(s).")
    chosen = {}
    if action != "check":
        if reasoning:
            for group in ("gsm8k", "math", "lighteval"):
                chosen[group] = choose_existing(ui, environments, group, group)
        else:
            model_list = (
                flags[flags.index("--models") + 1]
                if "--models" in flags
                else "qwen3-8b"
            )
            role = (
                "hybrid"
                if any(model != "qwen3-8b" for model in model_list.split(","))
                else "quality"
            )
            chosen["quality"] = choose_existing(
                ui, environments, role, "Quality evaluation"
            )
    existing = {group: path for group, path in chosen.items() if path}
    selected = existing.get("quality")
    python = (
        selected_python(ui, selected, prefer_first=bool(selected))
        if action != "check"
        else sys.executable
    )
    cache_value = ui.ask(
        "Hugging Face originals/data cache (q to cancel)",
        os.getenv("HF_HOME") or previous.get("hf_home") or str(default_cache()),
    )
    if cache_value.lower() == "q":
        raise KeyboardInterrupt
    cache = Path(cache_value).expanduser().resolve()
    if action == "prepare-only" and reasoning:
        credentials(ui)
    default = ROOT / "results" / datetime.now().strftime("setup-%Y%m%d-%H%M%S")
    while not work_dir:
        value = ui.ask("Setup output directory (q to cancel)", str(default))
        if value.lower() == "q":
            raise KeyboardInterrupt
        candidate = Path(value).expanduser().resolve()
        if not candidate.exists() or (
            candidate.is_dir() and not any(candidate.iterdir())
        ):
            work_dir = candidate
        else:
            ui.say("Select a new or empty output directory.")
    directory = work_dir.expanduser().resolve()
    command = [
        python,
        str(ROOT / "quantization/reproduce.py"),
        *flags,
        f"--{action}",
        "--work-dir",
        str(directory),
        "--hf-home",
        str(cache),
        "--non-interactive",
    ]
    if ui.ask("Start setup? [y/N]", "n").lower() not in ("y", "yes"):
        return 0
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError(f"Select an empty setup directory: {directory}")
    if quality := existing.get("quality"):
        command.extend(["--quality-python", quality])
    if reasoning:
        command = [
            python,
            str(ROOT / "tools/run_paper_reasoning.py"),
            f"--{action}",
            "--work-dir",
            str(directory),
            "--hf-home",
            str(cache),
            "--python",
            python,
        ]
        for group in ("gsm8k", "math", "lighteval"):
            if group in existing:
                flag = "gsm" if group == "gsm8k" else group
                command.extend([f"--{flag}-python", existing[group]])
    log = directory / "setup.log"
    output = directory / "setup.json"
    job = {"label": action_label, "status": "running", "data": {}}
    report = {
        "status": "running",
        "work_dir": str(directory),
        "estimated_seconds": None,
        "jobs": [job],
        "action": action,
        "profile": profile,
        "command": command,
        "hf_home": str(cache),
        "python": python,
        "log": str(log),
        "report_path": str(output),
        "detected_environments": environments,
        "selected_environments": existing,
    }

    def snapshot():
        save_report(output, report)

    ui.section("Run")
    ui.say(f"$ {shlex.join(command)}")
    started = time.monotonic()
    code = 1
    try:
        snapshot()
        code = run_child(command, log, snapshot, ui, report, job, started)
        job["status"] = report["status"] = "complete" if code == 0 else "failed"
    except KeyboardInterrupt:
        code = 130
        job["status"] = report["status"] = "interrupted"
    except OSError as error:
        job["status"] = report["status"] = "failed"
        report["error"] = str(error)
    report["elapsed_seconds"] = round(time.monotonic() - started, 2)
    report["readiness"] = result_details(directory, action)
    snapshot()
    note = ""
    if code == 0 and action != "check":
        latest = dict(
            previous, hf_home=str(cache), python=python, setup_report=str(output)
        )
        quality = report["readiness"].get("quality", {}).get("python")
        if quality:
            latest["quality_python"] = quality
        reasoning_python = {
            group: data["python"]
            for group, data in report["readiness"].items()
            if group in ("math", "lighteval") and data.get("python")
        }
        if reasoning_python:
            latest["reasoning_python"] = (
                previous.get("reasoning_python", {}) | reasoning_python
            )
        if gsm := report["readiness"].get("gsm8k", {}).get("python"):
            latest["gsm_python"] = gsm
        try:
            LATEST.parent.mkdir(parents=True, exist_ok=True)
            save_report(LATEST, latest)
            note = "The run menu will suggest these paths."
        except OSError:
            note = "The run menu can use the cache and Python paths in this report."
    ui.section("Results")
    ui.say(f"Setup {report['status']}  •  {profile}")
    ui.say(f"Report   {output}")
    ui.say(f"Log      {log}")
    ui.say(f"Cache    {cache}")
    ui.say(f"Detected Python 3.11 environments: {len(environments)}")
    if action == "check":
        readiness = report["readiness"]
        for role, info in readiness.get("python", {}).items():
            state = info.get("version", "unavailable")
            ui.say(f"Python ({role}): {state}")
            modules = info.get("modules", {})
            missing = [name for name in ("venv", "sqlite3") if not modules.get(name)]
            if modules and missing:
                ui.say("  Missing modules: " + ", ".join(missing))
        ui.say(
            "NVIDIA inventory: "
            + ("available" if readiness.get("gpu", {}).get("ok") else "unavailable")
        )
        ui.say("CUDA compiler: " + (readiness.get("cuda_compiler") or "not found"))
        ui.say("C compiler: " + (readiness.get("c_compiler") or "not found"))
        for environment in environments:
            roles = ", ".join(environment["roles"]) or "no matching GPU profile"
            ui.say(f"{environment['python']}  •  {roles}")
        for role in ("cache", "work"):
            item = readiness.get(role) or {}
            if "free_gib" in item:
                ui.say(f"{role.title()} filesystem free: {item['free_gib']:.1f} GiB")
    else:
        for group, value in report["readiness"].items():
            ui.say(f"{group}  {value.get('status', '')}  {value.get('python', '')}")
    if note:
        ui.say(note)
    return 0 if code == 0 else 130 if code == 130 else 1
