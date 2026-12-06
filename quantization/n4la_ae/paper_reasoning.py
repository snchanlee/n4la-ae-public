"""Reasoning stages for the unified paper runner, using the existing scorer.

Each GPU stage runs under its own leased process. Prompts and response journals
retain the existing strict completeness rules; no historical score is imported.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

from .paper_assets import ROOT, TASK_GROUPS, _write
from .paper_resources import stage_disk_gib


def plan_reasoning(config, output):
    """Plan fresh own-pruner generation and selected full/quick reasoning tasks."""
    output = Path(output).expanduser().resolve()
    reasoning = copy.deepcopy(config.get("reasoning", {}))
    profile = config.get("profile", "quick")
    if profile not in {"quick", "full"}:
        raise ValueError("Reasoning profile must be quick or full")
    if profile == "full":
        if reasoning.get("limit") is not None:
            raise ValueError("Full reasoning refuses question limits")
        if (
            reasoning.get("max_new_tokens") is not None
            and int(reasoning["max_new_tokens"]) < 32768
        ):
            raise ValueError(
                "Full reasoning requires the registered 32768-token budget"
            )
        if int(reasoning.get("context_tokens", 40960)) < 40960:
            raise ValueError(
                "Full reasoning requires the registered 40960-token context"
            )
    else:
        if reasoning.get("limit") is not None:
            reasoning.setdefault("quick_limit", reasoning["limit"])
        if reasoning.get("max_new_tokens") is not None:
            reasoning.setdefault("quick_tokens", reasoning["max_new_tokens"])
    config = copy.deepcopy(config)
    config["reasoning"] = reasoning
    tasks = reasoning.get(
        "tasks",
        (
            ["math500"]
            if profile == "quick"
            else ["mmlu", "gsm8k", "gpqa_diamond", "aime24", "math500"]
        ),
    )
    allowed = set().union(*TASK_GROUPS.values())
    if not tasks or len(tasks) != len(set(tasks)) or set(tasks) - allowed:
        raise ValueError("Invalid reasoning task selection")
    # This runner defaults to a newly generated candidate. Caller-supplied SPR
    # paths do not replace our-pruner generation or its source/input contract.
    if reasoning.get("spr") or reasoning.get("spr_1_4"):
        raise ValueError("Supply original NVFP4 only; SPR is generated with our pruner")
    for key in ("nvfp4", "model_dir", "tasks_dir", "calibration"):
        if not reasoning.get(key):
            raise ValueError("Missing reasoning." + key + "; run preparation first")
    pythons = reasoning.get("python", {})
    if isinstance(pythons, str):
        pythons = {"math": pythons}
    pruner_python = reasoning.get("pruner_python") or pythons.get("math")
    if not pruner_python:
        raise ValueError("Missing reasoning.pruner_python or reasoning.python.math")
    groups = [g for g, selected in TASK_GROUPS.items() if set(tasks) & selected]
    if any(not pythons.get(g) for g in groups):
        raise ValueError(
            "Supply separate reasoning.python environments for selected scorers"
        )
    plan = dict(
        schema_version=1,
        kind="reasoning",
        output=str(output),
        plan_file=str(output / "paper_reasoning_plan.json"),
        profile=profile,
        config=copy.deepcopy(config),
        tasks=list(tasks),
        generated_assets=str(output / "generated_assets.json"),
        stages=[],
        paper_protocol_identity_established=False,
        scope="fresh controlled paper-model requests; quick results are limited checks",
    )
    names = [("generate", pruner_python)] + [(g, pythons[g]) for g in groups]
    for stage, python in names:
        group = "math" if stage == "generate" else stage
        record = (
            config.get("environment_receipts", {}).get(group, {}).get("runtime_record")
        )
        stage_env = {}
        if record:
            from .runtime_env import apply_override

            stage_env = apply_override({}, record)
        # An absolute venv interpreter does not activate its executable tools.
        # FlashInfer invokes the environment's pinned ninja during CUDA JIT.
        stage_env["PATH"] = (
            str(Path(python).expanduser().absolute().parent)
            + os.pathsep
            + os.environ.get("PATH", os.defpath)
        )
        stage_env["MAX_JOBS"] = str(int(config.get("workers", 2)))
        plan["stages"].append(
            dict(
                name=stage,
                gpu_count=1,
                estimated_disk_gib=stage_disk_gib(
                    reasoning["nvfp4"], stage, reasoning=True
                ),
                argv=[
                    str(python),
                    "-m",
                    "n4la_ae.paper_reasoning",
                    "worker",
                    "--plan",
                    plan["plan_file"],
                    "--stage",
                    stage,
                ],
                result_file=(
                    plan["generated_assets"]
                    if stage == "generate"
                    else str(output / stage / profile / "completion.json")
                ),
                log=str(output / (stage + ".log")),
                env=stage_env,
            )
        )
    return plan


def _legacy_configs(plan):
    config, profile = plan["config"], plan["profile"]
    reasoning = config["reasoning"]
    output = Path(plan["output"])
    result = {}
    for group, names in TASK_GROUPS.items():
        tasks = [t for t in plan["tasks"] if t in names]
        if not tasks:
            continue
        result[group] = {
            "N4LA_REASONING_MODEL_DIR": str(reasoning["model_dir"]),
            "N4LA_REASONING_NVFP4": str(reasoning["nvfp4"]),
            "N4LA_REASONING_TASKS_DIR": str(reasoning["tasks_dir"]),
            "N4LA_REASONING_TASKS": ",".join(tasks),
            "N4LA_REASONING_OUTPUT_DIR": str(output / group),
            "N4LA_REASONING_BACKEND": reasoning.get("backend", "vllm-bfp8"),
            "N4LA_REASONING_QUICK_LIMIT": int(reasoning.get("quick_limit", 2)),
            "N4LA_REASONING_QUICK_TOKENS": int(reasoning.get("quick_tokens", 1024)),
            "N4LA_REASONING_CONTEXT": int(reasoning.get("context_tokens", 40960)),
            "N4LA_REASONING_WORKERS": int(config.get("workers", 2)),
            "N4LA_REASONING_GPU_MEMORY_UTILIZATION": float(
                reasoning.get("gpu_memory_utilization", 0.92)
            ),
        }
    return result


def leased_numeric_selector(environ=None, query=None, driver=None):
    """Resolve a held public-runner UUID to a vLLM-compatible numeric selector.

    This performs driver metadata queries before importing Torch. The proof is
    supplied only while the parent holds the real host lease; JEUS metadata is
    never fabricated on other hosts.
    """
    env = os.environ if environ is None else environ
    raw = env.get("N4LA_PAPER_LEASED_UUIDS", "")
    try:
        uuids = json.loads(raw)
    except (ValueError, TypeError) as error:
        raise ValueError(
            "Reasoning requires the unified runner held-lease proof"
        ) from error
    if not isinstance(uuids, list) or len(uuids) != 1 or not isinstance(uuids[0], str):
        raise ValueError("Reasoning requires exactly one held GPU UUID")
    expected = uuids[0]
    if not expected.startswith("GPU-"):
        raise ValueError("Expected a physical GPU UUID")
    query = query or (
        lambda: subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            text=True,
        )
    )
    inventory = {}
    for line in query().splitlines():
        index, uuid = [v.strip() for v in line.split(",", 1)]
        inventory[uuid] = index
    if expected not in inventory or env.get("CUDA_VISIBLE_DEVICES") not in (
        expected,
        inventory[expected],
    ):
        raise ValueError("CUDA selector does not match the held GPU")
    env["CUDA_VISIBLE_DEVICES"] = inventory[expected]
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if driver is None:
        from .gpu_selector import driver_uuid

        driver = driver_uuid
    if driver() != expected:
        raise ValueError("Numeric CUDA selector resolved to another GPU")
    return dict(
        expected_uuid=expected,
        physical_index=int(inventory[expected]),
        numeric_selector=inventory[expected],
    )


def worker(plan, stage):
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=True)
    config = plan["config"]
    group = "math" if stage == "generate" else stage
    record = config.get("environment_receipts", {}).get(group, {}).get("runtime_record")
    if record:
        from .runtime_env import apply_override

        # The parent stage also applies this before Python import. Recording the
        # same verified library here ensures pruner grandchildren inherit it.
        os.environ.update(apply_override(dict(os.environ), record))
    selector = leased_numeric_selector()
    _write(output / (stage + "_gpu_selector.json"), selector)
    if stage == "generate":
        from .bootstrap_reasoning import generate

        assets = dict(
            reasoning_configs=_legacy_configs(plan),
            calibration=str(config["reasoning"]["calibration"]),
        )
        spec = {
            "schema_version": 1,
            "models": ["reasoning32b"],
            "work_dir": str(output / "generation"),
            "hf_home": config["hf_home"],
        }
        updated = generate(spec, assets)
        if not updated.get("reasoning_generation", {}).get("identity"):
            raise RuntimeError("Our pruner did not publish a generation identity")
        _write(plan["generated_assets"], updated)
        return updated
    generated = json.loads(Path(plan["generated_assets"]).read_text())
    generation = generated.get("reasoning_generation", {})
    checkpoint = Path(generation.get("fused_export", "")).resolve()
    if not generation.get("identity") or not checkpoint.is_relative_to(
        (output / "generation").resolve()
    ):
        raise RuntimeError("Reasoning SPR is not bound to this own-pruner generation")
    settings_values = dict(generated["reasoning_configs"][stage])
    settings_values["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    from .ipc_paths import short_ipc_directory
    from .reasoning_cli import KEYS, Settings, build_plan, run_plan

    # CLI environment must not override the generated identity-bound settings.
    environment = {k: v for k, v in os.environ.items() if k not in KEYS}
    settings = Settings(settings_values, environ=environment, interactive=False)
    task_plan = build_plan(plan["profile"], settings)
    ipc = short_ipc_directory(output / ("ipc-" + stage))
    os.environ.update(VLLM_RPC_BASE_PATH=str(ipc), TMPDIR=str(ipc))
    return run_plan(task_plan, settings, resume=bool(config.get("resume", False)))


def collect_reasoning(plan):
    """Validate scorer completions and retain per-task means and uncertainty."""
    out = Path(plan["output"])
    generated_path = Path(plan["generated_assets"])
    generated = json.loads(generated_path.read_text())
    generation = generated.get("reasoning_generation", {})
    if (
        not generation.get("identity")
        or generation.get("label") != "controlled_regeneration_with_our_pruner"
    ):
        raise ValueError("Fresh reasoning generation proof missing")
    results, tasks_seen = [], set()
    protocols = json.loads((ROOT / "recipes/reasoning_profiles.json").read_text())[
        "tasks"
    ]
    for stage in plan["stages"]:
        if stage["name"] == "generate":
            continue
        path = Path(stage["result_file"])
        value = json.loads(path.read_text())
        expected = (
            "quick_limited_complete"
            if plan["profile"] == "quick"
            else "full_frozen_input_complete"
        )
        if value.get("status") != expected:
            raise ValueError("Reasoning completion has wrong scope: " + stage["name"])
        summary = path.with_name("summary.json")
        if json.loads(summary.read_text()) != value:
            raise ValueError("Reasoning completion and summary disagree")
        group_tasks = set(plan["tasks"]) & TASK_GROUPS[stage["name"]]
        actual = {(row["variant"], row["task"]) for row in value["summaries"]}
        if actual != {(v, t) for v in ("nvfp4", "spr-1:4") for t in group_tasks}:
            raise ValueError("Reasoning variant/task coverage incomplete")
        for row in value["summaries"]:
            if (
                not math.isfinite(row["accuracy_pct"])
                or not 0 <= row["accuracy_pct"] <= 100
            ):
                raise ValueError("Invalid reasoning accuracy")
            if plan["profile"] == "full":
                spec = protocols[row["task"]]
                if (row["questions"], row["repeats"], row["responses"]) != (
                    spec["questions"],
                    spec["repeats"],
                    spec["questions"] * spec["repeats"],
                ):
                    raise ValueError("Full reasoning response counts are incomplete")
        results.append(
            {
                "group": stage["name"],
                "result": value,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        tasks_seen.update(r["task"] for r in value["summaries"])
    if tasks_seen != set(plan["tasks"]):
        raise ValueError("Reasoning task coverage is incomplete")
    result = dict(
        status="complete",
        profile=plan["profile"],
        kind="reasoning",
        limited_check=plan["profile"] == "quick",
        tasks=plan["tasks"],
        generation_identity=generation["identity"],
        results=results,
        paper_protocol_identity_established=False,
    )
    _write(out / "paper_reasoning_summary.json", result)
    return result


def run_reasoning(plan):
    """Execute under already-held host GPU lease; orchestration may run stages itself."""
    _write(plan["plan_file"], plan)
    for stage in plan["stages"]:
        with Path(stage["log"]).open("a") as log:
            subprocess.run(
                stage["argv"],
                cwd=ROOT,
                env=dict(os.environ, **stage.get("env", {})),
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    return collect_reasoning(plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["worker"])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument(
        "--stage", choices=["generate", "math", "lighteval"], required=True
    )
    args = parser.parse_args(argv)
    return worker(json.loads(args.plan.read_text()), args.stage)


if __name__ == "__main__":
    main()
