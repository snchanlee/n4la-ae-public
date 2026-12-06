#!/usr/bin/env python3
"""Portable, single-variant replay of the registered paper-linked GSM8K inputs."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT_SHA = "079b219c569684e4339b5d15e93b80e319c1d989f648e79fdea8b287b6bb5f32"
BACKEND_SHA = "3076bfc7c17ed5da92338525fc11338f2fc709bef758698b308df73a62fba6a6"
VERSIONS = {
    "torch": "2.13.0",
    "transformers": "5.17.0",
    "vllm": "0.29.0",
    "lm_eval": "0.4.13",
    "compressed-tensors": "0.17.0",
}
GENERATION = {
    "until": ["Question:", "</s>", "<|im_end|>"],
    "do_sample": False,
    "temperature": 0.0,
}
FORBIDDEN = {
    "response",
    "responses",
    "raw_response",
    "scored_response",
    "correct",
    "scores",
    "predictions",
    "generated_token_ids",
    "filtered_resps",
    "resps",
}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def source_hashes():
    files = [
        Path(__file__).resolve(),
        HERE / "scripts/__init__.py",
        HERE / "scripts/bfp8_accuracy_backend.py",
        HERE / "registered_nvfp4.json",
    ]
    require(
        sha(HERE / "scripts/bfp8_accuracy_backend.py") == BACKEND_SHA,
        "Original BFP8 backend bytes changed",
    )
    return {str(p.relative_to(HERE)): sha(p) for p in files}


def validate_rows(rows):
    require(len(rows) == 6595, "Registered full input must contain 6595 requests")
    keys = []
    for row in rows:
        require(
            isinstance(row, dict) and not FORBIDDEN.intersection(row),
            "Generated responses/scores are forbidden in input",
        )
        required = {
            "task",
            "question_id",
            "repeat",
            "seed",
            "prompt",
            "prompt_sha256",
            "gold",
            "doc",
            "doc_hash",
            "generation_kwargs",
            "historical_prompt_tokens",
        }
        require(required.issubset(row), "Incomplete frozen input row")
        repeat = row["repeat"]
        require(type(repeat) is int and repeat in range(5), "Invalid repeat")
        require(
            row["task"] == "gsm8k" and row["seed"] == 24680 + repeat,
            "Wrong task/repeat seed",
        )
        require(
            isinstance(row["question_id"], str), "Question identity must be a string"
        )
        require(
            isinstance(row["prompt"], str)
            and hashlib.sha256(row["prompt"].encode()).hexdigest()
            == row["prompt_sha256"],
            "Prompt hash differs",
        )
        require(
            row["generation_kwargs"] == GENERATION, "Original generation kwargs differ"
        )
        require(
            isinstance(row["doc"], dict) and row["doc"].get("answer") == row["gold"],
            "Original gold/doc differs",
        )
        require(
            type(row["historical_prompt_tokens"]) is int
            and 0 < row["historical_prompt_tokens"] <= 8192,
            "Invalid historical token count",
        )
        keys.append((row["question_id"], repeat))
    require(len(set(keys)) == 6595, "Duplicate request")
    ids = [row["question_id"] for row in rows[:1319]]
    require(len(set(ids)) == 1319, "Incomplete question grid")
    require(
        keys == [(q, r) for r in range(5) for q in ids],
        "Original repeat-major request order differs",
    )
    return rows


def load_inputs(directory):
    directory = Path(directory).resolve()
    manifest = read(directory / "manifest.json")
    require(
        manifest.get("schema") == "n4la-exact-historical-gsm8k-inputs-v1",
        "Unknown frozen-input schema",
    )
    require(
        manifest.get("status") == "verified_paper_linked_inputs"
        and manifest.get("responses_exported") is False,
        "Unregistered/generated inputs",
    )
    require(
        (manifest.get("questions"), manifest.get("repeats"), manifest.get("requests"))
        == (1319, 5, 6595),
        "Manifest coverage differs",
    )
    filename = manifest.get("input_file", "gsm8k.jsonl")
    require(
        isinstance(filename, str)
        and not Path(filename).is_absolute()
        and ".." not in Path(filename).parts,
        "Input path must be relative",
    )
    file = directory / filename
    require(
        sha(file) == manifest.get("input_sha256") == INPUT_SHA,
        "Registered paper-input SHA256 differs",
    )
    rows = validate_rows([json.loads(line) for line in file.open() if line.strip()])
    return rows, dict(
        manifest_sha256=sha(directory / "manifest.json"),
        requests_sha256=sha(file),
        requests=6595,
    )


def check_versions():
    actual = {p: importlib.metadata.version(p) for p in VERSIONS}
    require(
        actual == VERSIONS,
        f"Matched runtime required: expected {VERSIONS}, found {actual}",
    )
    require(sys.version_info[:2] == (3, 11), "Validated runtime uses Python3.11")
    return actual


def validate_model(model, variant):
    model = Path(model).resolve()
    config = read(model / "config.json")
    require(
        config.get("model_type") == "qwen2"
        and config.get("num_hidden_layers") == 64
        and config.get("hidden_size") == 5120,
        "Expected DeepSeek-R1-Distill-Qwen-32B architecture",
    )
    quant = config.get("quantization_config", {})
    require(
        quant.get("quant_method") == "compressed-tensors"
        and "nvfp4" in json.dumps(quant).lower(),
        "Compressed-tensors NVFP4 export required; no BF16 substitution",
    )
    require(
        quant.get("kv_cache_scheme") is None and "lm_head" in quant.get("ignore", []),
        "BF16 KV/lm_head condition differs",
    )
    export = model / "spr_export.json"
    if variant == "nvfp4":
        require(not export.exists(), "SPR export cannot be labeled NVFP4")
    else:
        require(export.is_file(), "SPR requires companion pruner spr_export.json")
        meta = read(export)
        require(
            (
                meta.get("packed_weight_count"),
                meta.get("replaced_tensor_count"),
                meta.get("aligned_fused_group_count"),
            )
            == (448, 1344, 128),
            "Unexpected SPR fused-export contract",
        )
        require(
            meta.get("generation_label") == "controlled_regeneration_with_our_pruner"
            and Path(str(meta.get("pruned", ""))).name.endswith("s1of4f"),
            "SPR export must identify the companion pruner's SPR1:4 generation",
        )
    files = sorted(model.glob("*.safetensors"))
    require(files, "Model tensors missing")
    metadata = sorted(model.glob("*.json"))
    hashes = {p.name: sha(p) for p in [*files, *metadata]}
    if variant == "nvfp4":
        registered = read(HERE / "registered_nvfp4.json")
        require(
            all(
                hashes.get(name) == value for name, value in registered["files"].items()
            ),
            "NV checkpoint differs from the registered upstream revision/payload",
        )
    return model, hashes


def engine_kwargs(model):
    return dict(
        pretrained=str(model),
        tensor_parallel_size=2,
        dtype="bfloat16",
        max_model_len=40960,
        gpu_memory_utilization=0.85,
        max_num_seqs=32,
        max_num_batched_tokens=4096,
        enable_chunked_prefill=True,
        enforce_eager=True,
        trust_remote_code=True,
        worker_extension_cls="scripts.bfp8_accuracy_backend.BFP8WorkerExtension",
        seed=1234,
    )


def scorer():
    import lm_eval
    import yaml
    from lm_eval.api.metrics import exact_match_hf_evaluate
    from lm_eval.filters.extraction import RegexFilter
    from lm_eval.models.utils import postprocess_generated_text

    config_path = Path(lm_eval.__file__).parent / "tasks/gsm8k/gsm8k.yaml"
    config = yaml.safe_load(config_path.read_text())
    metric = dict(config["metric_list"][0])
    require(metric.pop("metric") == "exact_match", "Wrong official metric")
    metric.pop("aggregation")
    metric.pop("higher_is_better")
    filters = {}
    for item in config["filter_list"]:
        options = dict(item["filter"][0])
        require(
            options.pop("function") == "regex"
            and item["filter"][1] == {"function": "take_first"},
            "Official filter pipeline changed",
        )
        filters[item["name"]] = RegexFilter(**options)
    require(
        set(filters) == {"strict-match", "flexible-extract"},
        "Official GSM filters changed",
    )

    def grade(text, request, until):
        scored = postprocess_generated_text(text, until, "</think>")
        predictions = {}
        scores = {}
        for name, extraction in filters.items():
            prediction = list(extraction.apply([[scored]], [request["doc"]]))[0][0]
            predictions[name] = prediction
            scores[name] = int(
                exact_match_hf_evaluate(
                    references=[request["gold"]], predictions=[prediction], **metric
                )["exact_match"]
            )
        return dict(
            scored_response=scored,
            predictions=predictions,
            scores=scores,
            correct=scores["flexible-extract"],
        )

    metadata = dict(
        task_yaml_sha256=sha(config_path),
        filter_config=config["filter_list"],
        metric_kwargs=metric,
        official_source_sha256={
            Path(inspect.getfile(fn)).name: sha(inspect.getfile(fn))
            for fn in [postprocess_generated_text, RegexFilter, exact_match_hf_evaluate]
        },
        length_stops_forced_incorrect=False,
    )
    return grade, metadata


def worker(plan_path):
    from lm_eval.models.vllm_causallms import VLLM
    from vllm import SamplingParams

    plan_path = Path(plan_path)
    plan = read(plan_path)
    output = plan_path.parent
    require(
        plan["source_sha256"] == source_hashes(),
        "Scientific source changed after registration",
    )
    require(plan["runtime_packages"] == check_versions(), "Runtime changed")
    rows, binding = load_inputs(plan["inputs"])
    require(binding == plan["inputs_binding"], "Frozen inputs changed")
    if plan["profile"] == "smoke":
        rows = [
            r
            for r in rows
            if r["question_id"]
            in {q["question_id"] for q in rows[: plan["smoke_questions"]]}
        ]
    require(
        not (output / "responses.jsonl").exists()
        and not (output / "started.json").exists(),
        "Whole variant refuses resume/existing responses",
    )
    identity = sha(plan_path)
    save(
        output / "started.json",
        dict(
            identity=identity,
            pid=os.getpid(),
            started=time.time(),
            resume_allowed=False,
        ),
    )
    grade, metadata = scorer()
    save(output / "scorer.json", metadata)
    lm = VLLM(
        **engine_kwargs(plan["model"]),
        batch_size="auto",
        max_gen_toks=plan["max_new_tokens"],
        think_end_token="</think>",
    )
    report = lm.model.collective_rpc("bfp8_accuracy_report")
    require(
        len(report) == 2
        and all(
            r["linear_layers"] == r["expected_layers"] == 256
            and r["native_a4_linear"] is False
            for r in report
        ),
        "BFP8 backend replacement incomplete",
    )
    save(output / "backend.json", report)
    tokens = [lm.tok_encode(r["prompt"]) for r in rows]
    require(
        all(
            len(ids) == r["historical_prompt_tokens"]
            and len(ids) + plan["max_new_tokens"] <= 40960
            for ids, r in zip(tokens, rows, strict=True)
        ),
        "Historical prompt token counts/truncation differ",
    )
    save(
        output / "tokenization.json",
        dict(
            requests=len(rows),
            all_historical_counts_match=True,
            input_token_ids_sha256=hashlib.sha256(
                json.dumps(tokens, separators=(",", ":")).encode()
            ).hexdigest(),
        ),
    )
    done = []
    eos = lm.tokenizer.decode(lm.eot_token_id)
    journal = output / "responses.jsonl"
    for repeat in range(5):
        indices = [i for i, r in enumerate(rows) if r["repeat"] == repeat]
        for start in range(0, len(indices), 32):
            batch = indices[start : start + 32]
            params = []
            untils = []
            for i in batch:
                options, until, cap = lm.modify_gen_kwargs(
                    dict(
                        rows[i]["generation_kwargs"],
                        max_gen_toks=plan["max_new_tokens"],
                    ),
                    eos=eos,
                    default_max_gen_toks=plan["max_new_tokens"],
                )
                require(
                    cap == plan["max_new_tokens"] and options["temperature"] == 0.0,
                    "Registered generation budget changed",
                )
                params.append(
                    SamplingParams(
                        max_tokens=cap,
                        stop=[s for s in until if s == eos],
                        seed=24680 + repeat,
                        **options,
                    )
                )
                untils.append(until)
            started = time.monotonic()
            results = lm._model_generate(
                requests=[tokens[i] for i in batch],
                generate=True,
                sampling_params=params,
            )
            require(len(results) == len(batch), "Missing generation output")
            fresh = []
            for i, result, until in zip(batch, results, untils, strict=True):
                request = rows[i]
                value = result.outputs[0]
                require(
                    result.prompt_token_ids == tokens[i],
                    "Generation input mapping differs",
                )
                ids = list(value.token_ids)
                require(
                    0 < len(ids) <= plan["max_new_tokens"],
                    "Invalid generated token count",
                )
                fresh.append(
                    dict(
                        identity=identity,
                        variant=plan["variant"],
                        question_id=request["question_id"],
                        repeat=repeat,
                        seed=request["seed"],
                        gold=request["gold"],
                        prompt_sha256=request["prompt_sha256"],
                        prompt_tokens=len(tokens[i]),
                        raw_response=value.text,
                        generated_token_ids=ids,
                        generation_tokens=len(ids),
                        finish_reason=value.finish_reason,
                        stop_reason=value.stop_reason,
                        **grade(value.text, request, until),
                    )
                )
            with journal.open("a") as stream:
                for row in fresh:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            done.extend(fresh)
            save(
                output / "progress.json",
                dict(
                    responses=len(done),
                    expected=len(rows),
                    repeat=repeat,
                    last_batch_seconds=time.monotonic() - started,
                    updated=time.time(),
                ),
            )
            print("SAVED", plan["variant"], len(done), "/", len(rows), flush=True)
    require(
        len(done) == len(rows)
        and len({(r["question_id"], r["repeat"]) for r in done}) == len(rows),
        "Incomplete/duplicate generated grid",
    )
    result = dict(
        status="complete",
        profile=plan["profile"],
        limited_check=plan["profile"] != "full",
        paper_comparable=plan["profile"] == "full",
        variant=plan["variant"],
        requests=len(done),
        repeat_correct=[
            sum(r["correct"] for r in done if r["repeat"] == rep) for rep in range(5)
        ],
        accuracy_pct=100 * sum(r["correct"] for r in done) / len(done),
        responses_sha256=sha(journal),
        plan_sha256=identity,
        length_stops=sum(r["finish_reason"] == "length" for r in done),
        correct_length_stops=sum(
            r["finish_reason"] == "length" and r["correct"] == 1 for r in done
        ),
        finished=time.time(),
        no_exact_trajectory_replay_claim=True,
        SPR_freshness_not_inferred_by_evaluator=True,
    )
    save(output / "completion.json", result)


def inventory():
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return {
        p[1].strip(): dict(index=p[0].strip())
        for line in text.splitlines()
        if (p := line.split(","))
    }


@contextlib.contextmanager
def lease(devices, directory):
    directory = Path(directory).resolve() if directory else None
    info = inventory()
    selected = []
    for value in devices.split(","):
        value = value.strip()
        uuid = (
            value
            if value in info
            else next((u for u, v in info.items() if v["index"] == value), None)
        )
        require(uuid is not None, "GPU not found: " + value)
        selected.append(uuid)
    require(
        len(selected) == len(set(selected)) == 2,
        "The registered condition requires two distinct GPUs",
    )
    handles = []
    try:
        for uuid in (sorted(selected) if directory else ()):
            handle = (directory / (uuid + ".lock")).open("a")
            handles.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        apps = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader",
            ],
            text=True,
        )
        require(
            not any(
                line.split(",")[0].strip() in selected for line in apps.splitlines()
            ),
            "Selected GPU has compute processes",
        )
        yield selected, handles
    finally:
        for handle in reversed(handles):
            handle.close()


def run(args):
    versions = check_versions()
    rows, binding = load_inputs(args.inputs)
    model, model_hashes = validate_model(args.model, args.variant)
    output = Path(args.output).resolve()
    require(not output.exists(), "Output exists: whole-variant execution never resumes")
    require(
        model not in output.parents
        and Path(args.inputs).resolve() not in output.parents,
        "Outputs must be outside original model and frozen input directories",
    )
    timeout = None
    if args.timeout_hours is not None:
        require(
            math.isfinite(args.timeout_hours) and args.timeout_hours > 0,
            "Invalid timeout",
        )
        timeout = args.timeout_hours * 3600
    require(
        args.profile == "smoke" or args.smoke_max_tokens == 128,
        "Smoke token option cannot change full profile",
    )
    output.mkdir(parents=True)
    max_tokens = 32768 if args.profile == "full" else args.smoke_max_tokens
    require(
        0 < args.smoke_questions <= 1319 and 0 < max_tokens <= 32768,
        "Invalid smoke bounds",
    )
    plan = dict(
        schema="n4la-public-matched-gsm-v1",
        variant=args.variant,
        profile=args.profile,
        model=str(model),
        inputs=str(Path(args.inputs).resolve()),
        inputs_binding=binding,
        runtime_packages=versions,
        source_sha256=source_hashes(),
        model_sha256=model_hashes,
        engine_kwargs=engine_kwargs(model),
        max_new_tokens=max_tokens,
        smoke_questions=args.smoke_questions,
        no_resume=True,
        SPR_origin="caller supplied companion-pruner export; evaluator does not assert generation freshness",
    )
    save(output / "plan.json", plan)
    env = dict(
        os.environ,
        PYTHONPATH=str(HERE) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        PYTHONOPTIMIZE="",
        TOKENIZERS_PARALLELISM="false",
    )
    with tempfile.TemporaryDirectory(prefix="n4la-gsm-", dir="/tmp") as ipc, lease(
        args.devices, args.lease_dir
    ) as (uuids, handles):
        env.update(VLLM_RPC_BASE_PATH=ipc, TMPDIR=ipc)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["PYTHONUNBUFFERED"] = "1"
        save(
            output / "devices.json",
            dict(gpu_uuids=uuids, lease_directory=str(args.lease_dir) if args.lease_dir else None),
        )
        with (output / "execution.log").open("xb") as log:
            child = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "_worker",
                    "--plan",
                    str(output / "plan.json"),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=tuple(h.fileno() for h in handles),
            )
            start = (
                Path(f"/proc/{child.pid}/stat")
                .read_text()
                .rsplit(")", 1)[1]
                .split()[19]
            )
            save(
                output / "process.json",
                dict(pid=child.pid, starttime=start, started=time.time()),
            )

            def interrupted(signum, frame):
                raise RuntimeError("Execution interrupted by signal " + str(signum))

            previous = {
                s: signal.signal(s, interrupted)
                for s in (signal.SIGTERM, signal.SIGINT)
            }
            try:
                code = child.wait(timeout=timeout)
            except BaseException:
                proc = Path(f"/proc/{child.pid}/stat")
                if (
                    child.poll() is None
                    and proc.exists()
                    and proc.stat().st_uid == os.getuid()
                    and proc.read_text().rsplit(")", 1)[1].split()[19] == start
                    and os.getpgid(child.pid) == child.pid
                ):
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        if (
                            proc.exists()
                            and proc.read_text().rsplit(")", 1)[1].split()[19] == start
                        ):
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait()
                save(
                    output / "supervision.json",
                    dict(
                        status="failed_preserved",
                        pid=child.pid,
                        starttime=start,
                        finished=time.time(),
                    ),
                )
                raise
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
            require(
                code == 0,
                f"Worker exited{code}; preserve output and inspect execution.log",
            )
        require(plan["source_sha256"] == source_hashes(), "Scientific source changed")
        require(
            all(sha(model / name) == value for name, value in model_hashes.items()),
            "Model bytes changed",
        )
        result = read(output / "completion.json")
        require(
            result["requests"]
            == (6595 if args.profile == "full" else args.smoke_questions * 5),
            "Completion coverage differs",
        )
        save(
            output / "supervision.json",
            dict(
                status="complete",
                exit_code=0,
                model_bytes_after_match=True,
                finished=time.time(),
            ),
        )
    print(json.dumps(result))


def main():
    require(__debug__, "Optimized Python disables validation; unset PYTHONOPTIMIZE")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate-inputs")
    validate.add_argument("--inputs", required=True)
    sub.add_parser("check-env")
    execute = sub.add_parser("run")
    execute.add_argument("--inputs", required=True)
    execute.add_argument("--model", required=True)
    execute.add_argument("--variant", choices=["nvfp4", "spr-1:4"], required=True)
    execute.add_argument("--output", required=True)
    execute.add_argument("--devices", required=True)
    execute.add_argument("--lease-dir")
    execute.add_argument("--profile", choices=["full", "smoke"], default="full")
    execute.add_argument("--smoke-questions", type=int, default=1)
    execute.add_argument("--smoke-max-tokens", type=int, default=128)
    execute.add_argument("--timeout-hours", type=float)
    hidden = sub.add_parser("_worker", help=argparse.SUPPRESS)
    hidden.add_argument("--plan", required=True)
    args = parser.parse_args()
    if args.command == "validate-inputs":
        _, binding = load_inputs(args.inputs)
        print(json.dumps(dict(status="registered_inputs_verified", **binding)))
    elif args.command == "check-env":
        print(
            json.dumps(
                dict(runtime_packages=check_versions(), source_sha256=source_hashes())
            )
        )
    elif args.command == "_worker":
        worker(args.plan)
    else:
        run(args)


if __name__ == "__main__":
    main()
