"""Local frozen calibration inputs and non-mutating packed checkpoint views."""

import json
import struct
from pathlib import Path

from .common import read, require, write


def checkpoint_view(source, out):
    headers = {}
    for file in source.glob("*.safetensors"):
        with file.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            require(size <= 32 * 2**20, "Unexpected safetensors header size")
            headers.update(json.loads(stream.read(size)))
    packed = [
        name
        for name, item in headers.items()
        if name.endswith(".weight") and item.get("dtype") == "U8"
    ]
    require(
        packed
        and all(
            name[:-7] + ".weight_scale" in headers
            and name[:-7] + ".weight_scale_2" in headers
            for name in packed
        ),
        "Expected actual NVFP4 packed codes and scale tensors, not a dense checkpoint",
    )
    if (source / "metadata.json").is_file():
        return source
    index = source / "model.safetensors.index.json"
    names = (
        sorted(set(read(index)["weight_map"].values()))
        if index.exists()
        else [p.name for p in source.glob("*.safetensors")]
    )
    require(
        names,
        "No local packed safetensors found; pass --checkpoint with original NVFP4 weights",
    )
    view = out / "input_view"
    view.mkdir(exist_ok=True)
    for name in names:
        require(
            not Path(name).is_absolute() and ".." not in Path(name).parts,
            "Invalid checkpoint index path",
        )
        file = (source / name).resolve()
        require(file.is_file(), "Missing source shard: " + name)
        target = view / name
        if not target.exists():
            target.symlink_to(file)
    write(
        view / "metadata.json",
        dict(
            storage="nvfp4_packed",
            block_size=16,
            scale_dtype="float8_e4m3fn",
            scale2_dtype="float32",
            quant_method="nvidia_nvfp4",
            stage="original_local_hf_symlink_view",
        ),
    )
    return view


def source_checkpoint(p, out):
    return checkpoint_view(Path(p["checkpoint"] or p["model_dir"]), out)


def load_calibration(p):
    texts = []
    with Path(p["calibration"]).open() as f:
        for line in f:
            if line.strip():
                value = json.loads(line)
                text = value["text"]
                require(isinstance(text, str), "Calibration text must be string")
                texts.append(text)
    require(texts, "Calibration JSONL is empty")
    return texts
