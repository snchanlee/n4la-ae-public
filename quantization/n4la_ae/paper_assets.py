"""Portable preparation for six paper checkpoints and the reasoning model.

The public entrypoint uses only the standard library; heavy HF work runs under
the selected private Python. Preparation never generates SPR or allocates CUDA.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

from .paper_host import hf_cache_environment

ROOT = Path(__file__).resolve().parents[1]
MODELS = tuple(json.loads((ROOT / "recipes/paper_sources.json").read_text())["models"])
TASK_GROUPS = {
    "math": {"mmlu", "gsm8k", "math500"},
    "lighteval": {"gpqa_diamond", "aime24"},
}


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as f:
        os.chmod(temporary, 0o600)
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
    temporary.replace(path)


def _environment(config, group="quality"):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("N4LA_"):
            env.pop(key)
    env.update(hf_cache_environment(config["hf_home"]))
    env.update(
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=str(ROOT),
        PYTHONUNBUFFERED="1",
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS=str(config.get("workers", 2)),
        MAX_JOBS=str(config.get("workers", 2)),
        TOKENIZERS_PARALLELISM="false",
        PIP_CACHE_DIR=str(Path(config["work_dir"]) / "cache" / "pip"),
    )
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if config.get("allow_network", config.get("allow_download", False)):
            env.pop(key, None)
        else:
            env[key] = "1"
    record = config.get("environment_receipts", {}).get(group, {}).get("runtime_record")
    if record:
        from .runtime_env import apply_override

        env = apply_override(env, record)
    return env


def environment_probe(python, group, hybrid=False, runtime_record=None, *, cuda=None):
    """Import real modules before announcing readiness, without CUDA devices."""
    modules = [
        "sqlite3",
        "torch",
        "transformers",
        "huggingface_hub",
        "datasets",
        "safetensors",
    ]
    if group == "quality":
        modules += ["lm_eval", "math_verify"]
        if hybrid:
            modules += ["mamba_ssm", "causal_conv1d", "fla"]
    else:
        modules += ["vllm", "lm_eval" if group == "math" else "lighteval"]
        if group == "math":
            modules += ["math_verify"]
    script = (
        "import importlib,json,torch; "
        "names=" + repr(modules) + "; "
        "[importlib.import_module(n) for n in names]; "
        'print(json.dumps({"imports":names,"cuda_initialized":torch.cuda.is_initialized(), "torch_cuda":torch.version.cuda}))'
    )
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", PYTHONNOUSERSITE="1"
    )
    if runtime_record:
        from .runtime_env import apply_override

        env = apply_override(env, runtime_record)
    result = subprocess.run(
        [str(python), "-c", script],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=180,
    )
    if result.returncode:
        raise RuntimeError(
            f"{group} environment import check failed: " + result.stderr[-2500:]
        )
    parsed = json.loads(result.stdout.strip().splitlines()[-1])
    if parsed["cuda_initialized"]:
        raise RuntimeError("Preparation initialized CUDA unexpectedly")
    if cuda == "cu126" and parsed.get("torch_cuda") != "12.6":
        raise RuntimeError(
            f"quality environment requires CUDA 12.6, found {parsed.get('torch_cuda')}"
        )
    return parsed


def identity_digest(components):
    return hashlib.sha256(
        json.dumps(components, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _identity_worker():
    """Executed under the qualified Python; never imports CUDA-bearing modules."""
    import hashlib
    import importlib.metadata
    import importlib.util
    import json
    import os
    import sys
    from pathlib import Path

    def digest(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            for data in iter(lambda: f.read(8 << 20), b""):
                h.update(data)
        return h.hexdigest()

    packages = [
        "torch",
        "transformers",
        "lm_eval",
        "vllm",
        "math-verify",
        "lighteval",
        "mamba-ssm",
        "causal-conv1d",
        "flash-linear-attention",
        "fla-core",
        "triton",
        "numpy",
        "tokenizers",
        "huggingface_hub",
        "datasets",
        "accelerate",
        "safetensors",
        "compressed-tensors",
    ]
    distributions = {}
    for name in packages:
        try:
            distribution = importlib.metadata.distribution(name)
            record = distribution.read_text("RECORD")
            distributions[name] = {
                "version": distribution.version,
                "record_sha256": (
                    hashlib.sha256(record.encode()).hexdigest()
                    if record is not None
                    else None
                ),
            }
        except importlib.metadata.PackageNotFoundError:
            distributions[name] = None
    native = {}
    for name in ["selective_scan_cuda", "causal_conv1d_cuda"]:
        spec = importlib.util.find_spec(name)
        native[name] = (
            {"filename": Path(spec.origin).name, "sha256": digest(spec.origin)}
            if spec and spec.origin
            else None
        )
    runtime = None
    if len(sys.argv) > 1 and sys.argv[1]:
        value = json.loads(Path(sys.argv[1]).read_text())
        runtime = {"status": value["status"]}
        if value["status"] == "preload":
            runtime["library_sha256"] = digest(value["library"])
            if runtime["library_sha256"] != value["sha256"]:
                raise RuntimeError("Private C++ runtime changed")
    print(
        json.dumps(
            {
                "python_version": sys.version,
                "python_executable": os.path.abspath(sys.executable),
                "distributions": distributions,
                "native_binaries": native,
                "private_runtime": runtime,
            },
            sort_keys=True,
        )
    )


def environment_identity(python, runtime_record=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1")
    if runtime_record:
        from .runtime_env import apply_override

        env = apply_override(env, runtime_record)
    script = inspect.getsource(_identity_worker) + "\n_identity_worker()\n"
    result = subprocess.run(
        [str(python), "-c", script, str(runtime_record or "")],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    components = json.loads(result.stdout.strip().splitlines()[-1])
    return {"sha256": identity_digest(components), "components": components}


def prepare_environments(config):
    """Reuse a qualified supplied Python or install into a new private venv."""
    config = copy.deepcopy(config)
    work = Path(config["work_dir"]).expanduser().resolve()
    scope = config.get("scope", "all")
    groups = []
    if scope in ("quality", "all") and config.get("models", MODELS):
        groups.append("quality")
    reasoning = config.setdefault("reasoning", {})
    if scope in ("reasoning", "all"):
        tasks = reasoning.get(
            "tasks",
            (
                ["math500"]
                if config.get("profile", "quick") == "quick"
                else ["mmlu", "gsm8k", "gpqa_diamond", "aime24", "math500"]
            ),
        )
        groups += [g for g, names in TASK_GROUPS.items() if set(tasks) & names]
        if "math" not in groups:
            groups.append("math")  # Own-pruner generation environment.
    existing = reasoning.get("python", {})
    if isinstance(existing, str):
        existing = {"math": existing}
    else:
        existing = dict(existing)
    if config.get("reasoning_python"):
        existing.setdefault("math", config["reasoning_python"])
    if config.get("reasoning_lighteval_python"):
        existing.setdefault("lighteval", config["reasoning_lighteval_python"])
    envs = {}
    for group in dict.fromkeys(groups):
        from .runtime_env import ensure_runtime

        runtime_record = work / "preparation" / ("runtime-" + group + ".json")
        cuda = config.get("quality_cuda") if group == "quality" else None
        name = f"paper-{group}-{cuda}" if cuda else f"paper-{group}"
        destination = work / "envs" / name
        python = destination / "bin/python"
        supplied = (
            config.get("quality_python", config.get("python", sys.executable))
            if group == "quality"
            else existing.get(group)
        )
        hybrid = group == "quality" and any(
            m != "qwen3-8b" for m in config.get("models", MODELS)
        )
        if python.is_file() and (
            not supplied or os.path.abspath(supplied) == os.path.abspath(sys.executable)
        ):
            supplied = str(python)
        if supplied:
            try:
                ensure_runtime(runtime_record, python=str(supplied))
                proof = environment_probe(
                    supplied, group, hybrid, runtime_record, cuda=cuda
                )
                envs[group] = {
                    # Resolving a venv interpreter symlink selects the base
                    # interpreter and silently loses the virtual environment.
                    "python": str(Path(supplied).expanduser().absolute()),
                    "probe": proof,
                    "reused": True,
                    "runtime_record": str(runtime_record),
                }
                identity = environment_identity(supplied, runtime_record)
                envs[group].update(
                    identity=identity["sha256"],
                    identity_components=identity["components"],
                )
                continue
            except (OSError, RuntimeError, subprocess.SubprocessError):
                if not config.get("setup_environment", False):
                    raise
        elif not config.get("setup_environment", False):
            raise ValueError(
                "Supply reasoning.python." + group + " or enable setup_environment"
            )
        log = work / "preparation" / ("install-" + group + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        env = _environment(config)
        with log.open("a") as stream:
            if not python.exists():
                subprocess.run(
                    [
                        str(config.get("base_python", sys.executable)),
                        "-m",
                        "venv",
                        str(destination),
                    ],
                    check=True,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            # Native extensions are built after Torch, not in an isolated ABI.
            req = ROOT / (
                "requirements.txt"
                if group == "quality"
                else "configs/reasoning-" + group + ".requirements.txt"
            )
            pip_install = [str(python), "-m", "pip", "install"]
            if cuda == "cu126":
                torch_pin = next(
                    line
                    for line in req.read_text().splitlines()
                    if line.startswith("torch==")
                )
                subprocess.run(
                    pip_install
                    + [
                        "--index-url",
                        "https://download.pytorch.org/whl/cu126",
                        torch_pin + "+cu126",
                    ],
                    check=True,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            command = pip_install + ["-r", str(req)]
            if group == "math":
                command += [
                    "accelerate==1.13.0",
                    "safetensors==0.8.0",
                    "datasets==4.8.4",
                    "numpy==2.2.6",
                    "sqlitedict==2.1.0",
                ]
            subprocess.run(
                command, check=True, env=env, stdout=stream, stderr=subprocess.STDOUT
            )
            if group == "quality":
                extras = ["math-verify==0.9.0"]
                if hybrid:
                    extras += [
                        "flash-linear-attention==0.6.0",
                        "mamba-ssm==2.3.2.post1",
                        "causal-conv1d==1.6.2.post1",
                    ]
                subprocess.run(
                    [
                        str(python),
                        "-m",
                        "pip",
                        "install",
                        "--no-build-isolation",
                        *extras,
                    ],
                    check=True,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            subprocess.run(
                [str(python), "-m", "pip", "check"],
                check=True,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        ensure_runtime(runtime_record, python=str(python))
        proof = environment_probe(python, group, hybrid, runtime_record, cuda=cuda)
        envs[group] = {
            "python": str(python),
            "probe": proof,
            "reused": False,
            "log": str(log),
            "runtime_record": str(runtime_record),
        }
        identity = environment_identity(python, runtime_record)
        envs[group].update(
            identity=identity["sha256"], identity_components=identity["components"]
        )
    if "quality" in envs:
        config["quality_python"] = config["python"] = envs["quality"]["python"]
    reasoning["python"] = {g: v["python"] for g, v in envs.items() if g != "quality"}
    if reasoning["python"]:
        reasoning.setdefault("pruner_python", reasoning["python"]["math"])
    config["environment_receipts"] = envs
    return config


def prepare_assets(config):
    """Prepare missing originals/public inputs and return normalized config."""
    config = prepare_environments(config)
    work = Path(config["work_dir"]).expanduser().resolve()
    directory = work / "preparation"
    directory.mkdir(parents=True, exist_ok=True)
    request, result = directory / "asset_request.json", directory / "assets.json"
    _write(request, config)
    group = "quality" if "quality" in config["environment_receipts"] else "math"
    python = config["environment_receipts"][group]["python"]
    log = directory / "assets.log"
    with log.open("a") as stream:
        subprocess.run(
            [
                str(python),
                "-m",
                "n4la_ae.paper_assets",
                "worker",
                "--config",
                str(request),
                "--output",
                str(result),
            ],
            env=_environment(config, group),
            cwd=ROOT,
            check=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    return json.loads(result.read_text())


def provided_task_inputs(reasoning, tasks, profile, quick_limit):
    """Verify user-supplied response-free task exports with explicit lineage."""
    from .reasoning_inputs import read_requests

    supplied = reasoning.get("task_inputs", {})
    if not isinstance(supplied, dict) or set(supplied) - set(tasks):
        raise ValueError(
            "reasoning.task_inputs must map selected task names to frozen inputs"
        )
    if supplied and reasoning.get("tasks_dir"):
        raise ValueError("Use complete tasks_dir or per-task task_inputs, not both")
    registered = json.loads((ROOT / "recipes/reasoning_profiles.json").read_text())
    result = {}
    for task, item in supplied.items():
        expected = None
        if isinstance(item, dict):
            if not set(item) <= {"path", "sha256"} or not item.get("path"):
                raise ValueError(
                    "Provided task input requires path and optional sha256"
                )
            expected, item = item.get("sha256"), item["path"]
        if not isinstance(item, str):
            raise ValueError("Provided task input path must be a string")
        path = Path(item).expanduser().resolve()
        directory = path if path.is_dir() else path.parent
        data = directory / (task + ".jsonl")
        if not path.is_dir() and path != data:
            raise ValueError("Frozen task file must be named " + task + ".jsonl")
        manifest_file = directory / "manifest.json"
        manifest = json.loads(manifest_file.read_text())
        digest = hashlib.sha256(data.read_bytes()).hexdigest()
        if expected is not None and expected != digest:
            raise ValueError("Provided task SHA256 differs: " + task)
        declared = manifest.get("tasks", {}).get(task, {}).get("sha256")
        if declared and declared != digest:
            raise ValueError("Provided task manifest SHA256 differs: " + task)
        with data.open() as f:
            for line in f:
                if line.strip() and {
                    "response",
                    "responses",
                    "correct",
                    "finish_reason",
                    "generation_tokens",
                } & set(json.loads(line)):
                    raise ValueError(
                        "Provided task inputs must be response-free: " + task
                    )
        read_requests(directory, [task], registered, profile, quick_limit, 1)
        result[task] = {
            "path": str(data),
            "sha256": digest,
            "manifest_sha256": hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
            "provenance": manifest["tasks"][task],
        }
    return result


def merge_reasoning_tasks(output, generated, provided, tasks, profile, quick_limit):
    """Merge compatible new and supplied task inputs without copying responses."""
    import shutil

    from .reasoning_inputs import read_requests

    output = Path(output)
    output.mkdir(parents=True)
    manifest = {
        "schema_version": 1,
        "historical_paper_identity_established": False,
        "protocol": "controlled_inputs_with_explicit_per_task_lineage",
        "tasks": {},
    }
    generated_manifest = (
        json.loads((Path(generated) / "manifest.json").read_text()) if generated else {}
    )
    for task in tasks:
        if task in provided:
            record = provided[task]
            source = Path(record["path"])
            metadata = dict(
                record["provenance"],
                input_origin="provided_verified_response_free_export",
                source_manifest_sha256=record["manifest_sha256"],
            )
            if hashlib.sha256(source.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError("Provided task changed during preparation: " + task)
        else:
            source = Path(generated) / (task + ".jsonl")
            metadata = dict(
                generated_manifest["tasks"][task],
                input_origin="fresh_controlled_hf_builder",
            )
        destination = output / (task + ".jsonl")
        shutil.copyfile(source, destination)
        metadata["sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
        manifest["tasks"][task] = metadata
    _write(output / "manifest.json", manifest)
    registered = json.loads((ROOT / "recipes/reasoning_profiles.json").read_text())
    read_requests(output, tasks, registered, profile, quick_limit, 1)


def _prepare(config):
    from .bootstrap_assets import Assets
    from .bootstrap_tasks import prepare_reasoning_tasks

    registry = json.loads((ROOT / "recipes/paper_sources.json").read_text())
    spec = {
        "hf_home": config["hf_home"],
        "work_dir": config["work_dir"],
        "workers": config.get("workers", 2),
    }

    class PaperAssets(Assets):
        def resolve(self, key):
            if not key.startswith("paper:"):
                return super().resolve(key)
            from huggingface_hub import HfApi

            requested = self.settings[key]
            if key in self.lock:
                if self.lock[key]["requested"] != requested:
                    raise ValueError("Original source changed on resume: " + key)
                return self.lock[key]["sha"]
            info = HfApi().model_info(requested["repo"], revision=requested["revision"])
            if len(info.sha) != 40:
                raise ValueError("HF source revision was not immutable")
            self.lock[key] = {"requested": requested, "sha": info.sha}
            _write(self.lock_path, self.lock)
            return info.sha

    assets = PaperAssets(spec)
    overrides = config.get("sources", {})
    if set(overrides) - (set(MODELS) | {"reasoning32b"}):
        raise ValueError(
            "Unknown original source override; SPR downloads are forbidden"
        )
    for key, source in registry["models"].items():
        selected = overrides.get(key, source)
        if not isinstance(selected, dict) or set(selected) != {"repo", "revision"}:
            raise ValueError("Original source requires repo and revision: " + key)
        if selected["repo"] != source["repo"]:
            raise ValueError("Model identity substitution is forbidden: " + key)
        assets.settings["paper:" + key] = selected
    if "reasoning32b" in overrides:
        if overrides["reasoning32b"]["repo"] != registry["reasoning"]["repo"]:
            raise ValueError("Reasoning model identity substitution is forbidden")
        assets.settings["reasoning_nvfp4"] = overrides["reasoning32b"]
    allowed = config.get("allow_download", False)

    def missing(label, fn):
        if not allowed:
            raise ValueError(
                "Missing " + label + "; supply local inputs or enable allow_download"
            )
        return fn()

    out = copy.deepcopy(config)
    out["model_inputs"] = dict(config.get("model_inputs", {}))
    scope = config.get("scope", "all")
    selected = config.get("models", list(MODELS)) if scope in ("quality", "all") else []
    if set(selected) - set(MODELS):
        raise ValueError("Unsupported paper model")
    calibration = config.get("calibration")
    if not calibration:
        calibration = next(
            (
                v.get("calibration")
                for v in out["model_inputs"].values()
                if v.get("calibration")
            ),
            None,
        )
    needs_calibration = scope in ("reasoning", "all") or (
        selected and "spr" in config.get("methods", ["nvfp4", "spr"])
    )
    if not calibration and needs_calibration:
        calibration = str(missing("calibration", assets.calibration))
    texts = config.get("texts")
    if not texts and selected:
        texts = next(
            (v.get("texts") for v in out["model_inputs"].values() if v.get("texts")),
            None,
        )
    if not texts and selected:
        texts = str(missing("frozen Wiki/C4 texts", assets.evaluation_texts))
    for key in selected:
        row = dict(out["model_inputs"].get(key, {}))
        if not row.get("model_dir"):
            row["model_dir"] = str(
                missing(
                    key + " original snapshot", lambda k=key: assets.model("paper:" + k)
                )
            )
        row.setdefault("checkpoint", row["model_dir"])
        row.setdefault("calibration", calibration)
        row.setdefault("texts", texts)
        for field in ("model_dir", "checkpoint", "calibration", "texts"):
            if field == "calibration" and not row[field] and not needs_calibration:
                continue
            if not Path(row[field]).expanduser().exists():
                raise ValueError("Missing model input " + key + "." + field)
            row[field] = str(Path(row[field]).expanduser().resolve())
        out["model_inputs"][key] = row
        if key == "nano9b":
            from .paper_identity import warm_external_code

            row["external_code_binding"] = warm_external_code(
                key,
                row["model_dir"],
                allow_network=bool(config.get("allow_network", allowed)),
            )
    out["calibration"], out["texts"] = calibration, texts
    if scope in ("reasoning", "all"):
        reasoning = dict(out.get("reasoning", {}))
        if config.get("profile", "quick") == "quick":
            if reasoning.get("limit") is not None:
                reasoning.setdefault("quick_limit", reasoning["limit"])
            if reasoning.get("max_new_tokens") is not None:
                reasoning.setdefault("quick_tokens", reasoning["max_new_tokens"])
        else:
            if reasoning.get("limit") is not None:
                raise ValueError("Full reasoning refuses question limits")
            if (
                reasoning.get("max_new_tokens") is not None
                and int(reasoning["max_new_tokens"]) < 32768
            ):
                raise ValueError(
                    "Full reasoning requires the registered 32768-token budget"
                )
        if not reasoning.get("nvfp4"):
            reasoning["nvfp4"] = str(
                missing(
                    "reasoning32b original", lambda: assets.model("reasoning_nvfp4")
                )
            )
        reasoning.setdefault("model_dir", reasoning["nvfp4"])
        reasoning.setdefault("calibration", calibration)
        tasks = reasoning.get(
            "tasks",
            (
                ["math500"]
                if config.get("profile", "quick") == "quick"
                else ["mmlu", "gsm8k", "gpqa_diamond", "aime24", "math500"]
            ),
        )
        reasoning["tasks"] = tasks
        if not reasoning.get("tasks_dir"):
            quick_limit = int(reasoning.get("quick_limit", 2))
            provided = provided_task_inputs(
                reasoning, tasks, config.get("profile", "quick"), quick_limit
            )
            missing_tasks = [k for k in tasks if k not in provided]
            if missing_tasks and not allowed:
                raise ValueError(
                    "Supply reasoning.tasks_dir/task_inputs or enable allow_download"
                )
            revisions = {k: assets.resolve(k) for k in missing_tasks}
            identity = {
                "tasks": tasks,
                "revisions": revisions,
                "profile": config.get("profile", "quick"),
                "model_dir": reasoning["model_dir"],
                "quick_limit": reasoning.get("quick_limit", 2),
                "protocol": "fresh_controlled_hf_prompts_not_historical_paper_inputs",
                "provided_tasks": provided,
                "builder_sha256": hashlib.sha256(
                    Path(__file__).with_name("bootstrap_tasks.py").read_bytes()
                ).hexdigest(),
                "tokenizer_files": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(Path(reasoning["model_dir"]).iterdir())
                    if p.is_file() and p.suffix in {".json", ".jinja", ".model", ".txt"}
                },
            }

            def build(p):
                generated = p / "generated" if missing_tasks else None
                if missing_tasks:
                    prepare_reasoning_tasks(
                        generated,
                        reasoning["model_dir"],
                        missing_tasks,
                        config.get("profile", "quick"),
                        quick_limit,
                        assets.dataset,
                    )
                merge_reasoning_tasks(
                    p / "requests",
                    generated,
                    provided,
                    tasks,
                    config.get("profile", "quick"),
                    quick_limit,
                )

            directory = assets.frozen("reasoning", identity, build)
            reasoning["tasks_dir"] = str(directory / "requests")
        out["reasoning"] = reasoning
    out["asset_receipts"] = assets.receipts
    out["asset_lock"] = str(assets.lock_path)
    out["historical_input_identity_established"] = False
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["worker"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    _write(args.output, _prepare(json.loads(args.config.read_text())))


if __name__ == "__main__":
    main()
