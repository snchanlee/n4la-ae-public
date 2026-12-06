"""Reject mislabeled local checkpoints against immutable official source hashes."""

import hashlib
from pathlib import Path

from .cache_io import sha256_file
from .common import ROOT, read, require


def warm_external_code(model_key, model_dir, *, allow_network=False):
    """Resolve cross-repository auto_map code only at its qualified revision."""
    registry = read(ROOT / "recipes/paper_identity.json")["models"][model_key]
    external = registry.get("external_code")
    if not external:
        return None
    import inspect

    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    reference = read(Path(model_dir) / "config.json")["auto_map"][
        "AutoModelForCausalLM"
    ]
    require(
        reference.startswith(external["repo"] + "--"),
        "External NVIDIA code repository differs",
    )
    cls = get_class_from_dynamic_module(
        reference,
        str(model_dir),
        code_revision=external["revision"],
        local_files_only=not allow_network,
    )
    directory = Path(inspect.getfile(cls)).parent
    required = {"modeling_nemotron_h.py", "configuration_nemotron_h.py"}
    verified = {}
    for name, expected in external["files"].items():
        file = directory / name
        if not file.exists():
            require(
                name not in required, "Required pinned NVIDIA source missing: " + name
            )
            continue
        raw = file.read_bytes()
        checksum = hashlib.sha1(
            b"blob " + str(len(raw)).encode() + b"\0" + raw
        ).hexdigest()
        require(
            len(raw) == expected["bytes"] and checksum == expected["git_sha1"],
            "External NVIDIA code hash differs: " + name,
        )
        verified[name] = hashlib.sha256(raw).hexdigest()
    require(required <= set(verified), "Pinned NVIDIA model/config source incomplete")
    return dict(repo=external["repo"], revision=external["revision"], files=verified)


def verify_identity(model_key, model_dir, checkpoint, *, payload=False, memo_dir=None):
    registry = read(ROOT / "recipes/paper_identity.json")["models"][model_key]
    model_dir, checkpoint = Path(model_dir), Path(checkpoint)
    for name, expected in registry["metadata"].items():
        file = model_dir / name
        require(file.is_file(), "Missing registered model/tokenizer/code file: " + name)
        require(
            file.stat().st_size == expected["bytes"],
            "Wrong paper model metadata size: " + name,
        )
        if "git_sha1" in expected:
            raw = file.read_bytes()
            observed = hashlib.sha1(
                b"blob " + str(len(raw)).encode() + b"\0" + raw
            ).hexdigest()
            require(
                observed == expected["git_sha1"],
                "Wrong paper model configuration/tokenizer/code: "
                + model_key
                + "/"
                + name,
            )
        else:
            require(
                sha256_file(file, memo_dir=memo_dir) == expected["sha256"],
                "Wrong paper tokenizer: " + name,
            )
    native = (checkpoint / "metadata.json").exists() and read(
        checkpoint / "metadata.json"
    ).get("storage") == "nvfp4_packed"
    expected_files = registry.get("native_files") if native else registry["hf_weights"]
    require(
        expected_files,
        "Unregistered native source; use the official pinned original snapshot",
    )
    weight_names = {p.name for p in checkpoint.glob("*.safetensors")}
    require(
        weight_names
        == {name for name in expected_files if name.endswith(".safetensors")},
        "Checkpoint shard set differs from the registered paper original",
    )
    for name, expected in expected_files.items():
        file = checkpoint / name
        require(
            file.is_file() and file.stat().st_size == expected["bytes"],
            "Original checkpoint size/file differs: " + name,
        )
        if payload or name == "metadata.json":
            require(
                sha256_file(file, memo_dir=memo_dir) == expected["sha256"],
                "Original checkpoint SHA256 differs: " + name,
            )
    return dict(
        repo=registry["repo"],
        revision=registry["revision"],
        native=native,
        full_weight_sha256_verified=bool(payload),
    )
