"""Interactive preparation and execution of the CPU analytical simulator."""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cpu_limit():
    return (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )


def ask(label, default, read=input):
    value = read(f"{label} [{default}]: ").strip()
    return value or str(default)


def settings(argv=None, *, interactive=None, read=input):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("smoke", "full"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int)
    figures = parser.add_mutually_exclusive_group()
    figures.add_argument("--figures", dest="figures", action="store_true")
    figures.add_argument("--no-figures", dest="figures", action="store_false")
    parser.set_defaults(figures=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--non-interactive", action="store_true")
    parser.add_argument(
        "--check", action="store_true", help="Read-only environment checks"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print plan without writes or subprocesses",
    )
    args = parser.parse_args(argv)
    terminal = sys.stdin.isatty() if interactive is None else interactive
    wizard = terminal and not (args.non_interactive or args.check or args.dry_run)
    if wizard:
        print(
            "N4LA CPU simulator: smoke=48 points; full=5,400 rows and optional figures."
        )
    if args.mode is None:
        args.mode = ask("Mode (smoke/full)", "smoke", read) if wizard else "smoke"
    if args.mode not in ("smoke", "full"):
        parser.error("Mode must be smoke or full")
    default_output = ROOT / "results" / args.mode
    if args.output is None:
        args.output = (
            Path(
                ask("Output directory (new path for a fresh run)", default_output, read)
            )
            if wizard
            else default_output
        )
    if args.workers is None:
        default_workers = min(2, cpu_limit())
        args.workers = (
            int(ask("CPU workers", default_workers, read))
            if wizard
            else default_workers
        )
    if args.workers < 1:
        parser.error("Workers must be positive")
    args.workers = min(args.workers, cpu_limit())
    if args.figures is None:
        args.figures = args.mode == "full"
        if wizard and args.mode == "full":
            answer = ask(
                "Generate report/figures (yes/no; auto-install private dependencies)",
                "yes",
                read,
            ).lower()
            if answer not in ("yes", "y", "no", "n"):
                parser.error("Answer yes or no for figures")
            args.figures = answer in ("yes", "y")
    if args.figures and args.mode != "full":
        parser.error("Figures require full; smoke only performs numerical checks")
    args.output = args.output.expanduser().resolve()
    if args.output == ROOT or (
        args.output.is_relative_to(ROOT)
        and not args.output.is_relative_to(ROOT / "results")
    ):
        parser.error(
            "Choose an external output directory or a directory under results/"
        )
    if args.output == ROOT / "results":
        parser.error("Choose a run subdirectory under results/")
    return args


def environment_check(args):
    nearest = args.output.parent
    while not nearest.exists():
        nearest = nearest.parent
    free = shutil.disk_usage(nearest).free
    issues = []
    if sys.version_info < (3, 10):
        issues.append(
            "Use Python 3.10 or newer (PYTHON=/path/to/python scripts/one_stop.sh)."
        )
    if sys.flags.optimize:
        issues.append(
            "Unset PYTHONOPTIMIZE and run without -O; validation requires assertions."
        )
    if not sys.platform.startswith("linux"):
        issues.append("Use Linux; full simulation uses POSIX fork multiprocessing.")
    if not os.access(nearest, os.W_OK | os.X_OK):
        issues.append("Choose an output path with a writable parent.")
    if free < 512 * 1024**2:
        issues.append(
            "Allow at least 512 MiB free for numerical outputs; figures/environment need additional space."
        )
    if args.figures:
        if sys.version_info >= (3, 13):
            issues.append(
                "Pinned optional plotting packages require Python 3.10–3.12; choose that Python or --no-figures."
            )
        if (
            importlib.util.find_spec("venv") is None
            or importlib.util.find_spec("ensurepip") is None
        ):
            issues.append(
                "Install the matching Python venv/ensurepip package, or use --no-figures for standard-library simulation."
            )
        if free < 2 * 1024**3:
            issues.append(
                "Allow at least 2 GiB free for the private plotting environment and reports."
            )
    return dict(
        status="PASS" if not issues else "needs_attention",
        python=sys.version.split()[0],
        cpu_affinity_limit=cpu_limit(),
        output=str(args.output),
        free_bytes=free,
        figures=args.figures,
        gpu_required=False,
        model_downloads=False,
        numerical_dependencies="Python standard library",
        plotting_install="Private sibling setup directory only, if figures requested",
        guidance=issues,
    )


def plan(args):
    setup = args.output.with_name(args.output.name + ".setup")
    python = setup / "env/bin/python" if args.figures else Path(sys.executable)
    base = [str(python), "-B", str(ROOT / "reproduce.py")]
    common = ["--output", str(args.output), "--workers", str(args.workers)]
    commands = [[*base, args.mode, *common, *(["--resume"] if args.resume else [])]]
    if args.figures:
        commands.append([*base, "report", *common])
    commands.append([*base, "verify", *common])
    return dict(
        status="planned_not_executed",
        mode=args.mode,
        output=str(args.output),
        setup=str(setup),
        figures=args.figures,
        workers=args.workers,
        resume=args.resume,
        commands=commands,
        auto_install_plotting=args.figures,
        gpu_required=False,
        model_downloads=False,
    )


class PhaseFailure(RuntimeError):
    def __init__(self, returncode, log):
        self.returncode = returncode
        super().__init__(
            f"Phase failed (exit {returncode}); inspect {log}. Completed outputs are preserved. Use --resume after resolving the cause."
        )


def write_json(path, value):
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_logged(command, log, *, run=subprocess.run):
    print("Running:", " ".join(command), flush=True)
    print("Log:", log, flush=True)
    with Path(log).open("w") as stream:
        result = run(
            command,
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg"),
        )
    if result.returncode:
        raise PhaseFailure(result.returncode, log)


def execute(data, *, run=subprocess.run):
    setup = Path(data["setup"])
    setup.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = setup.lstat()
    if setup.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError(
            "Setup directory must be a private, owned directory (mode 0700); choose a fresh output path."
        )
    with (setup / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "This output is already being managed by another one-stop process"
            ) from exc
        output = Path(data["output"])
        if output.exists() and any(output.iterdir()) and not data["resume"]:
            raise RuntimeError(
                "Output is nonempty; choose a new output directory or --resume."
            )
        attempt = setup / "attempts" / uuid.uuid4().hex
        attempt.mkdir(parents=True, mode=0o700)
        completion = setup / "completion.json"
        if completion.exists():
            (attempt / "previous_completion.json").write_bytes(completion.read_bytes())
            completion.unlink()
        write_json(attempt / "plan.json", data)
        write_json(setup / "plan.json", data)
        state = dict(
            status="running",
            attempt=attempt.name,
            mode=data["mode"],
            output=data["output"],
            figures=data["figures"],
            started_unix=time.time(),
            phase="prepare",
            returncode=None,
        )

        def record(**changes):
            state.update(changes)
            write_json(attempt / "state.json", state)
            write_json(setup / "state.json", state)

        def phase(name, command):
            log = attempt / (name + ".log")
            record(phase=name, log=str(log))
            run_logged(command, log, run=run)

        record()
        try:
            if data["figures"]:
                python = setup / "env/bin/python"
                if not python.exists():
                    phase(
                        "install-venv",
                        [sys.executable, "-m", "venv", str(setup / "env")],
                    )
                phase(
                    "install-figures",
                    [
                        str(python),
                        "-m",
                        "pip",
                        "install",
                        "--disable-pip-version-check",
                        "--only-binary=:all:",
                        "--no-cache-dir",
                        "-r",
                        str(ROOT / "requirements-figures.txt"),
                    ],
                )
                phase("check-figures", [str(python), "-m", "pip", "check"])
            for i, command in enumerate(data["commands"], 1):
                phase(f"phase-{i}-{command[3]}", command)
        except (Exception, KeyboardInterrupt) as error:
            record(
                status="failed",
                finished_unix=time.time(),
                returncode=getattr(error, "returncode", None),
                error=str(error),
            )
            raise
        else:
            record(status="complete", finished_unix=time.time(), returncode=0)
            write_json(attempt / "completion.json", state)
            write_json(completion, state)
    print("Complete. Results and reference comparison:", output, flush=True)
    if data["figures"]:
        print("Report:", output / "REPORT.md", flush=True)


def main(argv=None):
    args = settings(argv)
    if args.dry_run:
        print(json.dumps(plan(args), indent=2))
        return 0
    checks = environment_check(args)
    print(json.dumps(checks, indent=2), flush=True)
    if args.check or checks["status"] != "PASS":
        return 0 if checks["status"] == "PASS" else 1
    execute(plan(args))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, ValueError) as error:
        print("Setup stopped:", error, file=sys.stderr)
        raise SystemExit(1)
