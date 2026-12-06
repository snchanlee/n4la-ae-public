#!/usr/bin/env python3
"""Run the four registered reasoning tasks and the paper-prompt GSM8K replay."""

import argparse
import fcntl
import getpass
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUANT = ROOT / "quantization"
GSM = ROOT / "quantization/gsm8k-replay"
INPUTS = ROOT / "quantization/gsm8k-replay/inputs"
CONFIG = ROOT / "configs/reasoning-full.json"
TASKS = ("mmlu", "gpqa_diamond", "aime24", "math500", "gsm8k")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(command, *, env=None, capture=False):
    return subprocess.run(
        [str(value) for value in command],
        cwd=ROOT,
        env=env,
        text=True,
        check=True,
        stdout=subprocess.PIPE if capture else None,
    ).stdout


def check_gsm_runtime(python=None):
    python = Path(python or sys.executable).expanduser().absolute()
    env = dict(os.environ)
    env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", os.defpath)
    pin = json.loads(run([python, GSM / "run.py", "check-env"], env=env, capture=True))
    run(
        [python, "-c", "import sqlite3; import torch"],
        env=dict(env, CUDA_VISIBLE_DEVICES=""),
        capture=True,
    )
    return python, env, pin


def prepare_gsm_runtime(args, work):
    """Prepare the matched replay independently of the bootstrap interpreter."""
    record = work / "preparation" / "runtime-gsm8k.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    supplied = args.gsm_python
    if not supplied and Path(args.python).is_file():
        candidate = subprocess.run(
            [str(args.python), str(GSM / "run.py"), "check-env"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1"),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if candidate.returncode == 0:
            supplied = args.python
    if supplied:
        python, env, pin = check_gsm_runtime(supplied)
        reused = True
    else:
        python = work / "envs" / "paper-gsm8k" / "bin" / "python"
        if python.is_file():
            try:
                python, env, pin = check_gsm_runtime(python)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            else:
                write(
                    record,
                    {"status": "compatible", "python": str(python), "reused": True},
                )
                return python, env, pin
        if not python.is_file():
            run([args.python, "-m", "venv", python.parent.parent])
        versions = runpy.run_path(str(GSM / "run.py"))["VERSIONS"]
        log = record.parent / "install-gsm8k.log"
        install_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1")
        install_env["PIP_CACHE_DIR"] = str(work / "cache" / "pip")
        print(f"Preparing matched GSM8K runtime; log: {log}", flush=True)
        with log.open("a") as stream:
            subprocess.run(
                [
                    str(python),
                    "-m",
                    "pip",
                    "install",
                    *[f"{k}=={v}" for k, v in versions.items()],
                ],
                check=True,
                env=install_env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            subprocess.run(
                [str(python), "-m", "pip", "check"],
                check=True,
                env=install_env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        python, env, pin = check_gsm_runtime(python)
        reused = False
    write(record, {"status": "compatible", "python": str(python), "reused": reused})
    return python, env, pin


def matched_variant(python, env, pin, args, parent, model, variant):
    smoke = args.smoke
    profile = "smoke" if smoke else "full"
    parent.mkdir(parents=True, exist_ok=True)
    attempts = sorted(parent.glob("attempt-*"))
    if attempts:
        previous = attempts[-1]
        supervision = previous / "supervision.json"
        if supervision.is_file() and read(supervision).get("status") == "complete":
            plan = read(previous / "plan.json")
            if (
                Path(plan["model"]).resolve() != model.resolve()
                or Path(plan["inputs"]).resolve() != INPUTS
                or plan["variant"] != variant
                or plan["profile"] != profile
                or (
                    smoke
                    and (plan["smoke_questions"], plan["max_new_tokens"]) != (2, 1024)
                )
                or plan["source_sha256"] != pin["source_sha256"]
                or plan["runtime_packages"] != pin["runtime_packages"]
            ):
                raise ValueError(
                    f"Completed {variant} run uses different inputs or runtime"
                )
            return previous
    number = int(attempts[-1].name.split("-")[1]) + 1 if attempts else 1
    for retry in range(2):
        output = parent / f"attempt-{number + retry:03d}"
        print(f"Running matched GSM8K {variant}; output: {output}", flush=True)
        command = [
            python,
            GSM / "run.py",
            "run",
            "--inputs",
            INPUTS,
            "--model",
            model,
            "--variant",
            variant,
            "--output",
            output,
            "--devices",
            args.gpus,
            *(["--lease-dir", args.lease_dir] if args.lease_dir else []),
        ]
        if smoke:
            command.extend(
                [
                    "--profile",
                    "smoke",
                    "--smoke-questions",
                    "2",
                    "--smoke-max-tokens",
                    "1024",
                ]
            )
        try:
            run(command, env=env)
            return output
        except subprocess.CalledProcessError:
            log = output / "execution.log"
            if (
                retry
                or (output / "responses.jsonl").exists()
                or not log.is_file()
                or "Engine core initialization failed"
                not in log.read_text(errors="replace")[-8192:]
            ):
                raise
            print(
                "GSM8K engine startup failed. Retrying once with symmetric memory disabled.",
                flush=True,
            )
            env = dict(env, VLLM_ALLREDUCE_USE_SYMM_MEM="0")


def execute(args, work):
    marker = work / "paper-reasoning-config.json"
    if marker.exists() and not args.resume:
        raise ValueError(
            "Use --resume with the original settings or select a new work directory"
        )
    python, env, pin = prepare_gsm_runtime(args, work)
    effective = {
        "python": str(args.python),
        "gsm_python": str(python),
        "hf_home": str(args.hf_home) if args.hf_home else None,
        "gpus": args.gpus,
        "lease_dir": str(args.lease_dir) if args.lease_dir else None,
    }
    if args.smoke:
        effective["smoke"] = True
    existing = {
        group: str(value)
        for group, value in (
            ("math", args.math_python),
            ("lighteval", args.lighteval_python),
        )
        if value
    }
    if existing:
        effective["reasoning_python"] = existing
    if marker.exists():
        if read(marker) != effective:
            raise ValueError(
                "Use --resume with the original settings or select a new work directory"
            )
    else:
        write(marker, effective)
    preparing = args.prepare_env or args.prepare_only
    controlled = work if preparing else work / "four-tasks"
    config_path = CONFIG
    if existing or args.smoke:
        config = read(CONFIG)
        if args.smoke:
            config["profile"] = "quick"
            config["reasoning"].update(quick_limit=2, quick_tokens=1024)
        if existing:
            config["reasoning"]["python"] = existing
        config_path = work / "reasoning-runtime.json"
        write(config_path, config)
    command = [
        args.python,
        QUANT / "reproduce.py",
        "--config",
        config_path,
        "--work-dir",
        controlled,
        "--base-python",
        args.python,
        "--non-interactive",
    ]
    if args.hf_home:
        command.extend(["--hf-home", args.hf_home])
    if preparing:
        command.append("--prepare-env" if args.prepare_env else "--prepare-only")
    else:
        command.extend(["--gpus", args.gpus])
        if args.lease_dir:
            command.extend(["--lease-dir", args.lease_dir])
    if (controlled / "paper_state.json").exists():
        command.append("--resume")
    print(
        (
            "Preparing registered reasoning environments and inputs"
            if preparing
            else "Running registered MMLU, GPQA-Diamond, AIME 2024 and MATH-500"
        ),
        flush=True,
    )
    run(command)
    if preparing:
        return
    results = read(controlled / "summary.json")["results"]
    if len(results) != 1:
        raise ValueError("Expected one completed reasoning result")
    result = results[0]
    if (
        result["status"] != "complete"
        or result["profile"] != ("quick" if args.smoke else "full")
        or set(result["tasks"]) != set(TASKS[:-1])
    ):
        raise ValueError("Expected the completed four-task reasoning result")
    attempt = Path(result["result_json"]).resolve().parent
    generation = read(attempt / "generated_assets.json")["reasoning_generation"]
    spr_model = Path(generation["fused_export"]).resolve()
    if (
        generation["identity"] != result["generation_identity"]
        or generation["label"] != "controlled_regeneration_with_our_pruner"
        or not spr_model.is_relative_to((attempt / "generation").resolve())
    ):
        raise ValueError("The GSM8K SPR checkpoint must come from this run's pruner")
    model = read(controlled / "resolved_config.json")["reasoning"]["nvfp4"]
    nv = matched_variant(
        python, env, pin, args, work / "gsm8k-nvfp4", Path(model), "nvfp4"
    )
    spr = matched_variant(
        python,
        env,
        pin,
        args,
        work / "gsm8k-spr",
        spr_model,
        "spr-1:4",
    )
    summary = {
        "tasks": TASKS,
        "four_task_results": result,
    }
    if args.smoke:
        summary["limited_check"] = True
        summary["gsm8k_smoke"] = {
            v: read(p / "completion.json") for v, p in (("nvfp4", nv), ("spr-1:4", spr))
        }
    else:
        summary["gsm8k"] = json.loads(
            run(
                [python, GSM / "compare_pair.py", "--nvfp4", nv, "--spr", spr],
                env=env,
                capture=True,
            )
        )
    write(work / "summary.json", summary)
    print(f"All five reasoning tasks complete: {work / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir", type=Path, default=os.getenv("N4LA_PAPER_WORK_DIR")
    )
    parser.add_argument("--hf-home", type=Path, default=os.getenv("HF_HOME"))
    parser.add_argument(
        "--gpus",
        default=os.getenv("N4LA_PAPER_GPUS"),
        help="Two authorized GPU indices or UUIDs",
    )
    parser.add_argument(
        "--lease-dir",
        type=Path,
        default=os.getenv("N4LA_PAPER_LEASE_DIR")
        or os.getenv("RESEARCH_GPU_LEASE_DIR"),
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=sys.executable,
        help="Python 3.11 bootstrap interpreter",
    )
    parser.add_argument(
        "--gsm-python",
        type=Path,
        default=os.getenv("N4LA_PAPER_GSM8K_PYTHON"),
        help="Reuse a qualified matched GSM8K interpreter; otherwise install privately",
    )
    parser.add_argument(
        "--math-python", type=Path, help="Reuse a prepared math interpreter"
    )
    parser.add_argument(
        "--lighteval-python", type=Path, help="Reuse a prepared LightEval interpreter"
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--prepare-env",
        action="store_true",
        help="Prepare all reasoning Python environments without a GPU",
    )
    action.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare reasoning environments, original models and inputs without a GPU",
    )
    action.add_argument(
        "--plan",
        action="store_true",
        help="Show the experiment plan without running stages",
    )
    action.add_argument(
        "--check-runtime",
        action="store_true",
        help="Verify the caller's matched GSM8K Python without allocating a GPU",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Check the first two questions of each task for both variants",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.check_runtime:
        try:
            _, _, pin = check_gsm_runtime(args.gsm_python)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            parser.exit(1, f"ERROR: {error}\n")
        print(json.dumps(pin, indent=2))
        return
    if args.plan:
        print(
            json.dumps(
                {
                    "model": "DeepSeek-R1-Distill-Qwen-32B",
                    "methods": ["NVFP4", "SPR-1:4"],
                    "registered_tasks": TASKS[:-1],
                    "limited_check": args.smoke,
                    "gsm8k": {
                        "source": "quantization/gsm8k-replay/inputs",
                        "requests_per_method": 10 if args.smoke else 6595,
                        "gpus": 2,
                        "runtime": "qualified existing or automatically installed",
                    },
                },
                indent=2,
            )
        )
        return
    preparing = args.prepare_env or args.prepare_only
    if not preparing:
        devices = [d.strip() for d in (args.gpus or "").split(",")]
        if len(devices) != 2 or len(set(devices)) != 2 or not all(devices):
            parser.error("Specify two distinct authorized GPU indices or UUIDs")
        args.gpus = ",".join(devices)
    for name in (
        "python",
        "hf_home",
        "lease_dir",
        "gsm_python",
        "math_python",
        "lighteval_python",
    ):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().absolute())
    if not args.work_dir:
        parser.error("Specify --work-dir")
    work = args.work_dir.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    # Torch derives a header cache path from the login name, even with a
    # configured Inductor cache. Numeric container users can lack passwd entries.
    try:
        getpass.getuser()
    except (KeyError, OSError):
        os.environ["LOGNAME"] = f"n4la-{os.getuid()}"
    os.environ.setdefault(
        "TORCHINDUCTOR_CACHE_DIR", str(work / "cache" / "torchinductor")
    )
    try:
        with (work / ".paper-reasoning.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(args, work)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        subprocess.SubprocessError,
    ) as error:
        parser.exit(1, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
