"""One isolated reasoning variant, resumable per frozen response identity."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
import re
import sys
from pathlib import Path

from .cache_io import fingerprint_file, sha256_file
from .common import ROOT, read, require, write
from .identity import code_fingerprint
from .reasoning_cli import request_key
from .reasoning_inputs import validate_paths
from .reasoning_scoring import likelihood_score, score_response


def read_jsonl(path):
    # ASCII newline delimits JSONL; str.splitlines corrupts embedded U+2028/U+2029.
    if not path.exists():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def token_receipt(ids, mode):
    ids = list(ids)
    require(
        all(isinstance(token, int) and not isinstance(token, bool) for token in ids),
        "Invalid engine prompt token IDs",
    )
    return dict(
        prompt_tokens=len(ids),
        prompt_token_ids_sha256=hashlib.sha256(
            json.dumps(ids, separators=(",", ":")).encode()
        ).hexdigest(),
        prompt_tokenization=mode,
    )


def likelihood_receipt(lm, prompt):
    # Use the selected official wrapper's exact context/continuation encoder.
    pairs = [lm._encode_pair(prompt, " " + choice) for choice in "ABCD"]
    receipts = [
        token_receipt(context + continuation, "lm_eval._encode_pair")
        for context, continuation in pairs
    ]
    wrapper_max_length = lm.max_length
    require(
        isinstance(wrapper_max_length, int) and wrapper_max_length > 1,
        "Invalid official likelihood wrapper max_length",
    )
    return dict(
        **token_receipt(
            lm.tok_encode(prompt),
            "lm_eval.tok_encode; registered no-truncation preflight",
        ),
        likelihood_wrapper_max_length=wrapper_max_length,
        likelihood_max_input_tokens=max(item["prompt_tokens"] for item in receipts),
        likelihood_pair_receipts=receipts,
    )


def instance_requests(prompt):
    from lm_eval.api.instance import Instance

    return [
        Instance(
            request_type="loglikelihood",
            doc={},
            arguments=(prompt, " " + choice),
            idx=index,
        )
        for index, choice in enumerate("ABCD")
    ]


def generation_settings(spec, cap, seed):
    if spec["mode"] == "greedy":
        return dict(temperature=0.0, max_tokens=cap, seed=seed)
    return dict(
        temperature=spec["temperature"],
        top_p=spec["top_p"],
        top_k=spec["top_k"] or -1,
        min_p=0.0,
        max_tokens=cap,
        seed=seed,
    )


class VLLMBackend:
    def __init__(self, plan, variant):
        version = importlib.metadata.version("vllm").split("+")[0]
        if version == "0.18.0":
            require(
                os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit(),
                "vLLM0.18 requires one numeric CUDA_VISIBLE_DEVICES index; keep the host UUID lease and use its verified numeric index",
            )
        try:
            from . import reasoning_vllm_backend  # noqa: F401
        except ImportError as error:
            raise RuntimeError(
                "The selected vLLM must support the version-checked BFP8 adapter; "
                "refusing native W4A4 substitution"
            ) from error
        arguments = dict(
            tokenizer=plan["model_dir"],
            tensor_parallel_size=1,
            safetensors_load_strategy=plan["safetensors_load_strategy"],
            dtype="bfloat16",
            max_model_len=plan["context_tokens"],
            gpu_memory_utilization=plan["gpu_memory_utilization"],
            max_num_seqs=1,
            max_num_batched_tokens=1024,
            enable_chunked_prefill=True,
            enforce_eager=True,
            trust_remote_code=False,
            worker_extension_cls="n4la_ae.reasoning_vllm_backend.BFP8WorkerExtension",
            seed=1234,
        )
        checkpoint = plan["checkpoints"][variant]["path"]
        if "mmlu" in plan["tasks"]:
            # Only MMLU needs the official harness likelihood wrapper and its
            # optional dependencies. Generative-only checks do not require Ray.
            from lm_eval.models.vllm_causallms import VLLM

            self.lm = VLLM(pretrained=checkpoint, batch_size=1, **arguments)
            self.engine = self.lm.model
        else:
            from vllm import LLM

            self.lm = None
            self.engine = LLM(model=checkpoint, **arguments)
        self.tokenizer = self.engine.get_tokenizer()
        reports = self.engine.collective_rpc("bfp8_accuracy_report")
        require(
            bool(reports)
            and all(
                r["linear_layers"] == r["expected_layers"] == 256
                and r["native_a4_linear"] is False
                for r in reports
            ),
            "Original BFP8 replacement is incomplete",
        )
        self.audit = dict(
            backend="vllm-bfp8",
            worker_reports=reports,
            generation_tokenization="vllm-string-add_special_tokens=True",
            prompt_token_receipt="RequestOutput.prompt_token_ids checked against encode(True); SHA256 of compact JSON integer list",
        )

    def prepare_prompt(self, prompt, task):
        if task == "mmlu":
            return likelihood_receipt(self.lm, prompt)
        return token_receipt(
            self.tokenizer.encode(prompt, add_special_tokens=True),
            "vllm-string-add_special_tokens=True",
        )

    def likelihood(self, prompt):
        return [
            float(score[0])
            for score in self.lm.loglikelihood(instance_requests(prompt))
        ]

    def generate(self, prompt, spec, cap, seed):
        from vllm import SamplingParams

        output = self.engine.generate(
            [prompt],
            SamplingParams(**generation_settings(spec, cap, seed)),
            use_tqdm=False,
            tokenization_kwargs={"add_special_tokens": True},
        )[0]
        expected = self.tokenizer.encode(prompt, add_special_tokens=True)
        require(
            output.prompt_token_ids == expected,
            "Engine prompt token IDs differ from explicit tokenizer encoding",
        )
        receipt = token_receipt(
            output.prompt_token_ids, "vllm-string-add_special_tokens=True"
        )
        result = output.outputs[0]
        reason = "eos" if result.finish_reason == "stop" else str(result.finish_reason)
        return dict(
            **receipt,
            response=result.text,
            generation_tokens=len(result.token_ids),
            finish_reason=reason,
        )


class NativeBackend:
    def __init__(self, plan, variant):
        import torch
        from lm_eval.models.huggingface import HFLM
        from sms.evaluation.hooks import _ActivationQuantHook
        from sms.utils import (
            load_raw_checkpoint,
            native_nvfp4_available,
            state_dict_has_packed_weights,
        )
        from sms.utils.nvfp4_fast_load import load_dequantized_streaming_student

        from .inputs import checkpoint_view
        from .reasoning_quant import bfp8_reference

        require(
            native_nvfp4_available(),
            "Native packed loader is unavailable; no BF16 fallback",
        )
        checkpoint = checkpoint_view(
            Path(plan["checkpoints"][variant]["path"]),
            Path(plan["output"]) / variant.replace(":", "_"),
        )
        state, meta, _ = load_raw_checkpoint(checkpoint)
        require(
            state is not None and state_dict_has_packed_weights(state),
            "Checkpoint does not contain native packed NVFP4 tensors",
        )
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            model, tokenizer = load_dequantized_streaming_student(
                plan["model_dir"],
                state,
                device_map="cuda:0",
                dtype=torch.bfloat16,
                trust_remote_code=False,
            )
        del state
        print(log.getvalue(), flush=True)
        zeros = [int(x) for x in re.findall(r"(\d+) meta→zero", log.getvalue())]
        require(
            zeros and not any(zeros),
            "Unresolved native checkpoint parameters would be zero-filled",
        )
        require(
            type(model).__name__ == "Qwen2ForCausalLM",
            "Unexpected reasoning model class",
        )
        self.hook = _ActivationQuantHook(model, bfp8_reference, skip_lm_head=True)
        require(
            self.hook is not None and len(self.hook._hooks) == 448,
            "Expected448 nativeQwen32B Linear activation hooks excluding lm_head",
        )
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.lm = HFLM(
            pretrained=model,
            tokenizer=tokenizer,
            device="cuda:0",
            batch_size=1,
            max_length=plan["context_tokens"],
        )
        self.audit = dict(
            backend="native-hf",
            activation_hooks=448,
            meta_to_zero=zeros,
            activation="BFP8 group16 FP32absmax/127; lm_head/attention operands/KV BF16",
        )

    def prepare_prompt(self, prompt, task):
        if task == "mmlu":
            return likelihood_receipt(self.lm, prompt)
        return token_receipt(
            self.tokenizer.encode(prompt, add_special_tokens=False),
            "native-hf-add_special_tokens=False",
        )

    def likelihood(self, prompt):
        return [
            float(score[0])
            for score in self.lm.loglikelihood(instance_requests(prompt))
        ]

    def generate(self, prompt, spec, cap, seed):
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        encoded = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        ).to("cuda:0")
        kwargs = dict(
            max_new_tokens=cap,
            do_sample=spec["mode"] == "sample",
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        if spec["mode"] == "sample":
            kwargs.update(
                temperature=spec["temperature"],
                top_p=spec["top_p"],
                top_k=max(0, spec["top_k"] or 0),
            )
        with torch.inference_mode():
            tokens = self.model.generate(**encoded, **kwargs)
        generated = tokens[0, encoded["input_ids"].shape[1] :]
        eos = self.tokenizer.eos_token_id
        endings = set(eos if isinstance(eos, list) else [eos])
        ended = bool(generated.numel() and int(generated[-1]) in endings)
        return dict(
            response=self.tokenizer.decode(generated, skip_special_tokens=True),
            generation_tokens=generated.numel(),
            finish_reason="eos" if ended else "length",
        )


def preflight_scorers(tasks):
    """Import and exercise selected scoring APIs before any model allocation."""
    from .reasoning_scoring import lighteval_score

    for task in tasks:
        if task == "mmlu":
            requests = instance_requests("Synthetic five-shot qualification Answer:")
            require(len(requests) == 4, "MMLU Instance API qualification failed")
        elif task == "math500":
            from math_verify import parse, verify

            parsed = parse(r"\boxed{1}")
            require(
                bool(parsed) and bool(verify(parsed, parsed)),
                "MATH scorer API qualification failed",
            )
        elif task in {"gpqa_diamond", "aime24"}:
            gold = "A" if task == "gpqa_diamond" else "1"
            text = "The answer is (A)." if task == "gpqa_diamond" else r"\boxed{1}"
            require(
                lighteval_score(task, text, gold) == 1,
                "LightEval scorer API qualification failed: " + task,
            )


def regrade_row(row):
    if row["task"] == "mmlu":
        return likelihood_score(row["loglikelihoods"], row["gold"])
    return score_response(
        row["task"], row["response"], row["gold"], row["finish_reason"]
    )


def execute_requests(plan, variant, identity, directory, backend_factory):
    """Testable journal loop; model-specific operations are injected."""
    path = directory / "responses.jsonl"
    completion = directory / "completion.json"
    if completion.exists():
        receipt = read(completion)
        require(
            receipt.get("identity") == identity
            and receipt.get("responses_sha256") == sha256_file(path),
            "Completed response journal hash/identity differs",
        )
    preflight_scorers({r["task"] for r in plan["requests"]})
    existing = read_jsonl(path)
    expected = {request_key(r): r for r in plan["requests"]}
    done = {}
    for row in existing:
        key = request_key(row)
        require(
            key in expected
            and key not in done
            and row["identity"] == identity
            and row["variant"] == variant,
            "Invalid resumed response identity/grid",
        )
        request = expected[key]
        require(
            row["prompt_sha256"]
            == hashlib.sha256(request["prompt"].encode()).hexdigest()
            and row["gold"] == request["gold"]
            and row["seed"] == request["seed"],
            "Resumed response input differs",
        )
        require(row["correct"] in (0, 1), "Invalid saved score")
        require(
            regrade_row(row)["correct"] == row["correct"],
            "Saved response score disagrees with fresh grading",
        )
        done[key] = row
    if set(done) == set(expected):
        return existing, dict(resumed_without_model_load=True)
    completion.unlink(missing_ok=True)
    backend = backend_factory(plan, variant)
    for request in plan["requests"]:
        key = request_key(request)
        if key in done:
            continue
        spec = plan["profile"]["tasks"][request["task"]]
        receipt = backend.prepare_prompt(request["prompt"], request["task"])
        count = receipt["prompt_tokens"]
        if request["task"] == "mmlu":
            registered_context = spec["context_tokens"]
            reserve = spec["prompt_reserve_tokens"]
            limit = min(registered_context, receipt["likelihood_wrapper_max_length"])
            receipt.update(
                mmlu_registered_context_tokens=registered_context,
                mmlu_prompt_reserve_tokens=reserve,
                mmlu_effective_context_bound=limit,
                mmlu_truncation_policy=spec["truncation_policy"],
            )
            require(
                count + reserve <= limit
                and receipt["likelihood_max_input_tokens"] <= limit - 1,
                "Frozen MMLU prompt exceeds registered no-truncation context/token budget",
            )
        else:
            require(
                count <= plan["context_tokens"] - plan["max_new_tokens"],
                "Frozen prompt would be truncated or exceed the context/token budget",
            )
        row = dict(
            task=request["task"],
            question_id=request["question_id"],
            repeat=request["repeat"],
            seed=request["seed"],
            gold=request["gold"],
            variant=variant,
            identity=identity,
            prompt_sha256=hashlib.sha256(request["prompt"].encode()).hexdigest(),
            **receipt,
            fewshot_seed=request.get("fewshot_seed"),
            fewshot_ids=request.get("fewshot_ids"),
        )
        if request["task"] == "mmlu":
            scores = backend.likelihood(request["prompt"])
            row.update(
                loglikelihoods=scores,
                **likelihood_score(scores, request["gold"]),
                finish_reason="eos",
                response=None,
                generation_tokens=0,
            )
        else:
            generated = backend.generate(
                request["prompt"], spec, plan["max_new_tokens"], request["seed"]
            )
            row.update(generated)
            row.update(
                score_response(
                    request["task"], row["response"], row["gold"], row["finish_reason"]
                )
            )
            row["generation_settings"] = generation_settings(
                spec, plan["max_new_tokens"], request["seed"]
            )
        with path.open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        done[key] = row
        print(
            "REASONING_RESPONSE",
            variant,
            request["task"],
            request["question_id"],
            request["repeat"],
            row["finish_reason"],
            flush=True,
        )
    return list(done.values()), backend.audit


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--variant", choices=["nvfp4", "spr-1:4"], required=True)
    args = parser.parse_args(argv)
    require(__debug__, "Run without Python optimization")
    record = read(args.plan)
    plan = record["plan"]
    variant = args.variant
    require(variant in plan["checkpoints"], "Variant is absent from plan")
    require(
        code_fingerprint() == plan["source_fingerprint"], "Reasoning source changed"
    )
    directory = Path(plan["output"]) / variant.replace(":", "_")
    validate_paths(
        directory,
        [
            Path(plan["model_dir"]),
            Path(plan["task_dir"]),
            *(Path(x["path"]) for x in plan["checkpoints"].values()),
        ],
    )
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.path.insert(0, str(ROOT / "runtime"))
        # Backends and CUDA are imported only if work remains.
        for task in plan["tasks"]:
            dependency = (
                "math-verify"
                if task == "math500"
                else (
                    "lighteval"
                    if task in {"aime24", "gpqa_diamond"}
                    else "lm_eval" if task == "mmlu" else None
                )
            )
            if dependency:
                try:
                    importlib.metadata.version(dependency)
                except importlib.metadata.PackageNotFoundError as error:
                    raise RuntimeError(
                        "Install the recorded reasoning scorer dependency before model loading: "
                        + dependency
                    ) from error
        factory = VLLMBackend if plan["backend"] == "vllm-bfp8" else NativeBackend
        rows, audit = execute_requests(
            plan, variant, record["identity"], directory, factory
        )
        require(
            len(rows) == len(plan["requests"]), "Incomplete reasoning response grid"
        )
        for name, entry in record["inputs"].items():
            require(
                fingerprint_file(name) == entry["fingerprint"], "Original input changed"
            )
        require(
            code_fingerprint() == plan["source_fingerprint"],
            "Source changed during worker execution",
        )
        versions = {}
        for name in [
            "torch",
            "transformers",
            "vllm",
            "lm_eval",
            "lighteval",
            "math-verify",
        ]:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        if (
            audit.get("resumed_without_model_load")
            and (directory / "runtime.json").exists()
        ):
            previous_audit = read(directory / "runtime.json")
            previous_audit["resumed_without_model_load"] = True
            previous_audit["resume_environment_versions"] = versions
            write(directory / "runtime.json", previous_audit)
        else:
            write(
                directory / "runtime.json",
                dict(
                    audit, versions=versions, activation=plan["profile"]["activation"]
                ),
            )
        write(
            directory / "completion.json",
            dict(
                status="complete",
                identity=record["identity"],
                responses=len(rows),
                responses_sha256=sha256_file(directory / "responses.jsonl"),
                limited_check=plan["limited_check"],
            ),
        )


if __name__ == "__main__":
    main()
