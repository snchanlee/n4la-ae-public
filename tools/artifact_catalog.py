"""Selectable paper experiments and recorded wall-clock estimates."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    # key, display, evaluation GPU count, SPR pruning minutes, evaluation minutes
    ("qwen3-8b", "Qwen3-8B", 1, 15, 24),
    ("nano9b", "Nemotron-Nano-9B-v2", 1, 5, 19),
    ("qwen3.6-35b-a3b", "Qwen3.6-35B-A3B", 1, 4, 45),
    ("nemotron3-nano-30b-a3b", "Nemotron-3-Nano-30B-A3B", 1, 10, 219),
    ("qwen3.5-122b-a10b", "Qwen3.5-122B-A10B", 2, 56, 60),
    ("nemotron3-super-120b-a12b", "Nemotron-3-Super-120B-A12B", 2, 41, 60),
)
REASONING_MINUTES = (
    ("SPR pruning and fused export", 114),
    ("MMLU", 132),
    ("GPQA-Diamond", 1290),
    ("GSM8K (paper protocol)", 1566),
    ("AIME 2024", 3960),
    ("MATH-500", 2160),
)
CUSTOM_CHOICES = (
    "Figure 8 — area, power and efficiency",
    "Figure 10 — headline system results",
    "Figure 10(c) — full bandwidth sweep",
    "Table I — full quality (select models and methods)",
    "Table III — all five reasoning tasks",
)


@dataclass(frozen=True)
class Job:
    key: str
    label: str
    kind: str
    gpus: int
    seconds: int
    argv: tuple[str, ...]
    timing_note: str = ""
    details: tuple[tuple[str, int], ...] = ()

    def command(self, python, output, settings):
        command = [python, str(ROOT / self.argv[0]), *self.argv[1:]]
        if not self.gpus:
            return command + ["--output", str(output)]
        if self.kind == "quality" and settings.get("quality_python"):
            command.extend(["--quality-python", settings["quality_python"]])
        if self.kind == "reasoning":
            if path := settings.get("gsm_python"):
                command.extend(["--gsm-python", path])
            for group in ("math", "lighteval"):
                if path := settings.get("reasoning_python", {}).get(group):
                    command.extend([f"--{group}-python", path])
        return command + [
            "--work-dir",
            str(output),
            "--hf-home",
            settings["hf_home"],
            "--gpus",
            ",".join(settings["gpus"][: self.gpus]),
        ]


def quick_jobs():
    return [
        Job(
            "quick",
            "Qwen3-8B NVFP4 · Quick PPL",
            "quality",
            1,
            70,
            (
                "quantization/reproduce.py",
                "--config",
                str(ROOT / "configs/quick.json"),
                "--non-interactive",
            ),
            "With a prepared Python environment, the recorded cold-cache run also took under 1 h.",
        )
    ]


def custom_jobs(choices, models=(), methods=(), *, reasoning_smoke=False):
    jobs = []
    for choice in choices:
        if choice == 1:
            jobs.append(
                Job(
                    "figure8",
                    CUSTOM_CHOICES[0],
                    "figure8",
                    0,
                    1,
                    ("simulator/tools/reproduce_hardware.py", "figure8"),
                )
            )
        elif choice == 2:
            jobs.append(
                Job(
                    "figure10",
                    CUSTOM_CHOICES[1],
                    "figure10",
                    0,
                    20,
                    (
                        "simulator/tools/reproduce_hardware.py",
                        "figure10",
                        "--workers",
                        "6",
                    ),
                )
            )
        elif choice == 3:
            jobs.append(
                Job(
                    "sweep",
                    CUSTOM_CHOICES[2],
                    "sweep",
                    0,
                    903,
                    ("simulator/reproduce.py", "full", "--workers", "2"),
                )
            )
        elif choice == 4:
            for model, name, gpus, prune, evaluation in models:
                details = [("SPR pruning", prune * 60)] if "spr" in methods else []
                details.extend(
                    (f"{m.upper()} evaluation", evaluation * 60) for m in methods
                )
                jobs.append(
                    Job(
                        model,
                        f"Table I · {name} ({', '.join(methods)})",
                        "quality",
                        gpus,
                        sum(seconds for _, seconds in details),
                        (
                            "quantization/reproduce.py",
                            "--profile",
                            "full",
                            "--scope",
                            "quality",
                            "--models",
                            model,
                            "--methods",
                            ",".join(methods),
                            "--batch-size",
                            "4",
                            "--non-interactive",
                        ),
                        details=tuple(details),
                    )
                )
        elif choice == 5 and reasoning_smoke:
            jobs.append(
                Job(
                    "reasoning-smoke",
                    "Table III · two questions per task",
                    "reasoning",
                    2,
                    9_211,  # Measured end-to-end with prepared inputs on two B200s.
                    ("tools/run_paper_reasoning.py", "--smoke"),
                    "Includes SPR pruning. GSM8K retains all five repeats.",
                )
            )
        elif choice == 5:
            details = tuple((name, minutes * 60) for name, minutes in REASONING_MINUTES)
            jobs.append(
                Job(
                    "reasoning",
                    CUSTOM_CHOICES[4],
                    "reasoning",
                    2,
                    sum(seconds for _, seconds in details),
                    ("tools/run_paper_reasoning.py",),
                    "Reasoning baseline uses batched validation; the shipped serial stages can take longer.",
                    details,
                )
            )
    return jobs
