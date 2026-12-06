"""Generate the 32B SPR checkpoint with our pruner, then export fused CT.

The one-stop runner must hold its admitted GPU lease before invoking this
module. Conversion/export use CPU only; pruning runs in an isolated subprocess.
No SPR checkpoint is downloaded or adopted from a previous experiment.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from .bootstrap_conversion import convert_ct_to_native, export_fused_ct, source_shards
from .cache_io import sha256_file
from .common import ROOT, read, require, write

# Reviewed source snapshots: the swap candidates are formerly collapsed M1
# positions, and the CLI role set reaches both pruning paths unchanged. These
# hashes deliberately fail closed after any source edit; review the semantics
# before accepting another snapshot rather than silently inferring metadata.
_LEGACY_CONTRACT_SOURCES = {
    "runtime/sms/pruner.py": frozenset(
        {
            "c2c3abfc97f0130006ad9e2132dbe246cc5d0bbdcbc538328dcc7203b8d12fe9",
            # Reviewed storage-only extension: structural enforcement and role
            # propagation match the original AST; default arithmetic is unchanged.
            "a73b2908cd7d831aa2ede23d7fdf2424de27dddce7e85e6df5c81e8cb0205340",
        }
    ),
    "runtime/sms/cli/pruning.py": frozenset(
        {"b5a9655603f76c7a9e58ee7f8cf1a629e2ab411ab37f1c1617b5ee12797ef9f3"}
    ),
}


def _argument_value(arguments, flag):
    values = []
    for index, argument in enumerate(arguments):
        if argument == flag:
            require(index + 1 < len(arguments), f"Missing argument value: {flag}")
            values.append(arguments[index + 1])
        elif argument.startswith(flag + "="):
            values.append(argument.split("=", 1)[1])
    require(len(values) == 1, f"Expected exactly one argument: {flag}")
    require(values[0] and not values[0].startswith("--"), f"Invalid argument: {flag}")
    return values[0]


def validate_generated_contract(
    metadata, recipe, *, runtime_root=ROOT, pruner_args=None
):
    """Validate reported fields and prove two legacy reporting omissions.

    This checks a generation call contract, not historical checkpoint identity
    or accuracy. The caller must bind the supplied source and argv to its run.
    The original metadata is never edited, including when a field is omitted.
    """
    expected = recipe.get("expected_metadata", {})
    missing = []
    for key, value in expected.items():
        if key in metadata:
            require(metadata[key] == value, f"Generated recipe mismatch: {key}")
        else:
            require(
                key in {"swap_targets", "act_refine_roles"},
                f"Generated recipe missing metadata: {key}",
            )
            missing.append(key)
    arguments = list(recipe["pruner_args"] if pruner_args is None else pruner_args)
    argument_evidence = {}
    if "act_refine_roles" in expected:
        raw_roles = _argument_value(arguments, "--act_refine_roles")
        roles = sorted({role.strip() for role in raw_roles.split(",") if role.strip()})
        require(
            roles == sorted(set(expected["act_refine_roles"])),
            "Generated argument mismatch: act_refine_roles",
        )
        argument_evidence = dict(
            flag="--act_refine_roles", value=raw_roles, roles=roles
        )
    sources = {}
    if missing:
        for relative, accepted in _LEGACY_CONTRACT_SOURCES.items():
            source = Path(runtime_root) / relative
            digest = sha256_file(source) if source.is_file() else None
            require(
                digest in accepted,
                f"Unreviewed legacy contract implementation: {relative}",
            )
            sources[relative] = digest
    inferred = {}
    if "swap_targets" in missing:
        require(
            expected["swap_targets"] == "demoted"
            and metadata.get("structural_search") == "swap",
            "Unsupported missing swap_targets contract",
        )
        inferred["swap_targets"] = dict(
            basis="reviewed_fixed_implementation",
            value="demoted",
            semantics=(
                "pruner.py: was_collapsed = was_m1 & collapse_mask; "
                "can = is_m1_now[:, kp] & was_collapsed[:, cp]. "
                "Swap destinations are previously collapsed M1 positions."
            ),
            source_sha256=sources,
        )
    if "act_refine_roles" in missing:
        inferred["act_refine_roles"] = dict(
            basis="explicit_argv_and_reviewed_role_dispatch",
            value=copy.deepcopy(expected["act_refine_roles"]),
            argument=argument_evidence,
            semantics=(
                "CLI string -> _parse_role_set -> prune_model act_refine_roles "
                "-> _role_enabled in native and generic paths; eligible layers "
                "outside this role set have activation refinement disabled."
            ),
            source_sha256=sources,
        )
    return dict(
        schema_version=1,
        status="generation_contract_validated",
        claim="reported_metadata_and_effective_call_contract_only",
        reported_metadata=copy.deepcopy(metadata),
        effective_contract=copy.deepcopy(expected),
        inferred_fields=inferred,
        pruner_args=arguments,
        role_argument_evidence=argument_evidence,
        historical_checkpoint_identity_established=False,
    )


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _files(folder):
    return sorted(
        p
        for p in Path(folder).rglob("*")
        if p.is_file() and ".hash_memo" not in p.parts
    )


def _hashes(folder, memo=None):
    return {
        str(p.relative_to(folder)): sha256_file(p, memo_dir=memo)
        for p in _files(folder)
    }


def _stage(output, identity, action, *, memo):
    """Publish only fully hashed outputs; incomplete attempts remain for diagnosis."""
    output = Path(output)
    receipt = output.with_name(output.name + ".complete.json")
    if output.exists():
        print("Verify generated stage: " + output.name, flush=True)
        require(receipt.is_file(), f"Unverified stage output: {output}")
        saved = read(receipt)
        require(saved.get("identity") == identity, "Stage identity changed")
        require(
            saved.get("files") == _hashes(output, memo), "Generated stage bytes changed"
        )
        return output
    require(not receipt.exists(), "Completion receipt exists without artifacts")
    output.parent.mkdir(parents=True, exist_ok=True)
    attempt = Path(
        tempfile.mkdtemp(prefix=output.name + ".attempt-", dir=output.parent)
    )
    staged = attempt / "result"
    print("Generate stage: " + output.name, flush=True)
    action(staged)
    files = _hashes(staged, memo)
    require(bool(files), "Stage produced no artifacts")
    staged.rename(output)
    write(
        receipt,
        dict(
            schema_version=1,
            identity=identity,
            files=files,
            status="complete",
            claim="artifact_generation_only",
        ),
    )
    attempt.rmdir()
    return output


def _prune(request):
    """Child-only import isolates pruner's global patches and device allocations."""
    sys.path.insert(0, str(ROOT / "runtime"))
    import numpy as np
    import sms.pruner as pruner
    import torch

    seed = request["recipe"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.update(request["recipe"].get("environment", {}))
    texts = []
    with Path(request["calibration"]).open() as handle:
        for line in handle:
            record = json.loads(line)
            require(
                isinstance(record.get("text"), str) and bool(record["text"].strip()),
                "Invalid local calibration record",
            )
            texts.append(record["text"])
    require(bool(texts), "Empty frozen calibration")

    def frozen(quick_test=False, calib_source="mixed", **kwargs):
        require(
            not quick_test and calib_source == request["recipe"]["calibration_source"],
            "Frozen calibration recipe mismatch",
        )
        return texts, []

    pruner.load_calib_and_eval_texts = frozen
    sys.argv = [
        "sms.pruner",
        "--model",
        request["model"],
        "--source_checkpoint",
        request["native"],
        "--output_dir",
        request["output"],
        "--device_map",
        "auto",
        *request["recipe"]["pruner_args"],
    ]
    pruner_args = list(sys.argv[1:])
    pruner.main()
    candidates = [
        p.parent
        for p in Path(request["output"]).rglob("metadata.json")
        if read(p).get("stage") == "pruning" and read(p).get("structured") == "1:4"
    ]
    require(
        len(candidates) == 1, "Pruner did not produce exactly one SPR-1:4 checkpoint"
    )
    require(
        bool(list(candidates[0].glob("weights-*.safetensors"))),
        "Pruner produced no weights",
    )
    metadata = read(candidates[0] / "metadata.json")
    contract = validate_generated_contract(
        metadata, request["recipe"], pruner_args=pruner_args
    )
    write(Path(request["output"]) / "generation_contract.json", contract)
    write(
        Path(request["output"]) / "generated_checkpoint.json",
        dict(
            relative_path=str(candidates[0].relative_to(request["output"])),
            historical_checkpoint_identity_established=False,
        ),
    )


def _run_pruner(model, native, calibration, output, recipe, attempt_root):
    request = dict(
        model=str(model),
        native=str(native),
        calibration=str(calibration),
        output=str(output),
        recipe=recipe,
    )
    request_path = Path(attempt_root) / "prune_request.json"
    write(request_path, request)
    log_path = Path(attempt_root) / "prune.log"
    print("Pruning progress and log: " + str(log_path), flush=True)
    with log_path.open("w") as log:
        log_path.chmod(0o600)
        command = [
            sys.executable,
            "-u",
            "-m",
            "n4la_ae.bootstrap_reasoning",
            "--prune-request",
            str(request_path),
        ]
        child = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            result = child.wait()
        except BaseException:
            child.terminate()
            child.wait()
            raise
        finally:
            child.stdout.close()
        if result:
            raise subprocess.CalledProcessError(result, command)
    request_path.rename(Path(output) / "prune_request.json")
    (Path(attempt_root) / "prune.log").rename(Path(output) / "prune.log")


def generate(spec, assets):
    """Return an updated assets receipt. A quick profile still uses full pruning."""
    require(spec.get("schema_version") == 1, "Unsupported one-stop specification")
    updated = copy.deepcopy(assets)
    if "reasoning32b" not in spec.get("models", []):
        return updated
    recipe_path = ROOT / "recipes/reasoning_generation.json"
    recipe = read(recipe_path)
    require(
        recipe.get("schema_version") == 1 and recipe.get("structured") == "1:4",
        "Invalid reasoning generation recipe",
    )
    configs = assets.get("reasoning_configs", {})
    require(bool(configs), "Missing reasoning asset configuration")
    exemplar = next(iter(configs.values()))
    source = Path(exemplar["N4LA_REASONING_NVFP4"]).resolve()
    model = Path(exemplar.get("N4LA_REASONING_MODEL_DIR", source)).resolve()
    require(
        all(
            Path(c["N4LA_REASONING_NVFP4"]).resolve() == source
            for c in configs.values()
        ),
        "Reasoning axes have different NVFP4 source checkpoints",
    )
    require(
        not (source / "spr_export.json").exists(),
        "Baseline must be original NVFP4, not SPR",
    )
    calibration = Path(
        assets.get("suite_config", {}).get("N4LA_CALIBRATION_JSONL")
        or assets.get("calibration", "")
    ).resolve()
    require(calibration.is_file(), "Missing frozen local calibration JSONL")
    work = Path(spec["work_dir"]).resolve()
    memo = work / ".hash_memo"
    source_files = [
        *source_shards(source),
        *[p for p in source.iterdir() if p.is_file() and p.suffix in {".json", ".py"}],
    ]
    source_files = sorted(set(source_files))
    source_hashes = {p.name: sha256_file(p, memo_dir=memo) for p in source_files}
    runtime_hashes = {
        str(p.relative_to(ROOT)): sha256_file(p)
        for p in sorted((ROOT / "runtime/sms").rglob("*.py"))
    }
    for name in ("bootstrap_conversion.py", "bootstrap_reasoning.py"):
        runtime_hashes["n4la_ae/" + name] = sha256_file(ROOT / "n4la_ae" / name)
    model_files = sorted(
        p for p in model.iterdir() if p.is_file() and p.suffix in {".json", ".py"}
    )
    model_hashes = {p.name: sha256_file(p, memo_dir=memo) for p in model_files}
    require("config.json" in model_hashes, "Model configuration missing")
    inputs = dict(
        source=source_hashes,
        source_path=str(source),
        model_files=model_hashes,
        model_path=str(model),
        calibration_sha256=sha256_file(calibration, memo_dir=memo),
        recipe=recipe,
        code=runtime_hashes,
    )
    identity = _digest(inputs)
    root = work / "reasoning32b" / identity
    root.mkdir(parents=True, exist_ok=True)
    write(
        root / "generation_inputs.json",
        dict(schema_version=1, identity=identity, **inputs),
    )
    native_id = _digest(
        dict(
            source=source_hashes,
            conversion=runtime_hashes["n4la_ae/bootstrap_conversion.py"],
        )
    )
    native = (
        Path(spec["hf_home"]).resolve() / "n4la-native" / native_id / "nvidia_nvfp4"
    )
    if not native.exists():
        from .bootstrap_assets import disk_budget

        disk_budget(
            native.parent,
            sum(p.stat().st_size for p in source_shards(source)),
        )
    _stage(
        native,
        native_id,
        lambda out: convert_ct_to_native(source, out, expected_weights=448),
        memo=memo,
    )
    pruned_root = root / "prune_work"
    _stage(
        pruned_root,
        identity,
        lambda out: _run_pruner(model, native, calibration, out, recipe, out.parent),
        memo=memo,
    )
    generated = read(pruned_root / "generated_checkpoint.json")
    relative = Path(generated["relative_path"])
    require(
        not relative.is_absolute() and ".." not in relative.parts,
        "Invalid generated checkpoint path",
    )
    pruned = pruned_root / relative
    export = root / "spr_vllm_fused"
    _stage(
        export, identity, lambda out: export_fused_ct(source, pruned, out), memo=memo
    )
    require(
        source_hashes == {p.name: sha256_file(p, memo_dir=memo) for p in source_files},
        "Original source changed during generation",
    )
    require(
        model_hashes == {p.name: sha256_file(p, memo_dir=memo) for p in model_files},
        "Model/tokenizer inputs changed during generation",
    )
    require(
        inputs["calibration_sha256"] == sha256_file(calibration, memo_dir=memo),
        "Calibration changed during generation",
    )
    for config in updated["reasoning_configs"].values():
        config["N4LA_REASONING_SPR_1_4"] = str(export)
    updated["reasoning_generation"] = dict(
        schema_version=1,
        identity=identity,
        manifest=str(root / "generation_inputs.json"),
        native=str(native),
        pruned=str(pruned),
        fused_export=str(export),
        historical_checkpoint_identity_established=False,
        label="controlled_regeneration_with_our_pruner",
        accuracy_evaluation_completed=False,
    )
    return updated


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prune-request", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.prune_request:
        _prune(read(args.prune_request))
        return
    require(
        args.config and args.assets and args.output,
        "--config, --assets and --output are required",
    )
    updated = generate(read(args.config), read(args.assets))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, updated)


if __name__ == "__main__":
    main()
