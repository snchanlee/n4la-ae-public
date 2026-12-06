"""Fixed NVIDIA Llama-3.3-70B snapshot and packed-layout verification.

Planning reads metadata and bounded safetensors headers only. The GPU worker
also verifies payload hashes, reusing the runner's identity-checked hash memo.
"""

import hashlib
import math
import struct
from pathlib import Path

from .cache_io import sha256_file
from .common import read, require

MODEL_KEY = "llama3.3-70b"
REPOSITORY = "nvidia/Llama-3.3-70B-Instruct-NVFP4"
REVISION = "f792b707002f2c613e0729c6b37bbcedc4efa94e"
METADATA_SHA256 = {
    "config.json": "e7cbee89103cc488ef55c142c2a2a376ea00ce67b49c3ae9282d944107d97c33",
    "model.safetensors.index.json": "ce9278eebd8b608480455059b7d5abcad9f2d0b594221faf0e1a5d8bc6728bff",
    "tokenizer.json": "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b",
    "tokenizer_config.json": "5c756ad6048c884974a331963ae3c3e1624b548a11174dadda02a69041c87352",
    "special_tokens_map.json": "1b1835caa5b4d70acaa210fa222b0036f1882f9525c4660fd4810fb3e1e40ff8",
    "hf_quant_config.json": "83aec68f59d6d62bf3c43feb439eac248202b017f1aa014450e57af9a55e7282",
}
SHARD_SPECS = {
    "model-00001-of-00009.safetensors": (
        4989342736,
        "a74f146988a79d5f85aa72b73c59c5df3e0f82a33b1d464f97aa6f232446f8e8",
    ),
    "model-00002-of-00009.safetensors": (
        4898263386,
        "06279ed785b12bcd77cdf4929c12e89dcba54b9bc122aba9ad8c28ea0f48eca2",
    ),
    "model-00003-of-00009.safetensors": (
        4945447880,
        "e4d7f3f0016f28f8f924469a0ea78b7cac03e49e6217e2d66d40099bb3d01d02",
    ),
    "model-00004-of-00009.safetensors": (
        4945447872,
        "546a5556e147952fd73585c933e26e085ed930c33287bed461981bb42f2546d0",
    ),
    "model-00005-of-00009.safetensors": (
        4992668346,
        "2d25d2373ef3898d4eedcf7935a28ce74335c75fe4376b19ac55c7c0ef556803",
    ),
    "model-00006-of-00009.safetensors": (
        4983197070,
        "1a52977e1b1c9094d543aa7614e5a5f4c2184c98b46a768f90f6e088b0cb6719",
    ),
    "model-00007-of-00009.safetensors": (
        4945447872,
        "1b9c5d23fcfa5d1ce4c29922e459dd61bdfdc052a7fc423bddb1dc8dc12b19e0",
    ),
    "model-00008-of-00009.safetensors": (
        4992668346,
        "906b5fb504b99bbe21078cddaf0135cba6fc0eb62b30b74d181a06117027d3fa",
    ),
    "model-00009-of-00009.safetensors": (
        3016840884,
        "e8a5a8d96b7c315abd04052dc19a7ff4191c5b7b8108e6a8f5a093fc9abbb95e",
    ),
}
ARCHITECTURE = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "num_hidden_layers": 80,
    "hidden_size": 8192,
    "intermediate_size": 28672,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "vocab_size": 128256,
}


def validate_model_config(config):
    for key, expected in ARCHITECTURE.items():
        require(config.get(key) == expected, "Llama70 architecture mismatch: " + key)
    require(not config.get("auto_map"), "Llama70 must use built-in Transformers code")


def validate_runtime_model(model):
    require(
        type(model).__name__ == "LlamaForCausalLM"
        and type(model).__module__ == "transformers.models.llama.modeling_llama",
        "Llama70 requires the built-in LlamaForCausalLM class",
    )
    validate_model_config(model.config.to_dict())
    require(len(model.model.layers) == 80, "Llama70 runtime must have 80 layers")
    return dict(
        model_class=type(model).__module__ + "." + type(model).__name__, model_layers=80
    )


def projection_shapes():
    shapes = {}
    for layer in range(80):
        prefix = f"model.layers.{layer}."
        for role, output in [
            ("q_proj", 8192),
            ("k_proj", 1024),
            ("v_proj", 1024),
            ("o_proj", 8192),
        ]:
            shapes[prefix + "self_attn." + role] = (output, 8192)
        for role in ["gate_proj", "up_proj"]:
            shapes[prefix + "mlp." + role] = (28672, 8192)
        shapes[prefix + "mlp.down_proj"] = (8192, 28672)
    return shapes


def validate_packed_layout(headers):
    shapes = projection_shapes()
    packed = {
        name
        for name, item in headers.items()
        if name.endswith(".weight") and item.get("dtype") == "U8"
    }
    require(
        packed == {name + ".weight" for name in shapes},
        "Llama70 requires all 560 packed projection weights",
    )
    for prefix, (output, inputs) in shapes.items():
        weight = headers[prefix + ".weight"]
        require(
            weight["shape"] == [output, inputs // 2],
            "Llama70 packed shape mismatch: " + prefix,
        )
        scale = headers.get(prefix + ".weight_scale", {})
        require(
            scale.get("dtype") == "F8_E4M3"
            and scale.get("shape") == [output, inputs // 16],
            "Llama70 FP8 block scale mismatch: " + prefix,
        )
        scale2 = headers.get(prefix + ".weight_scale_2", {})
        # The pinned ModelOpt0.23 export uses F32 scalars and BF16[1].
        require(
            scale2.get("dtype") in {"F32", "BF16"} and scale2.get("shape") in ([], [1]),
            "Llama70 global scale mismatch: " + prefix,
        )
    for name in ["model.embed_tokens.weight", "lm_head.weight"]:
        item = headers.get(name, {})
        require(
            item.get("dtype") == "BF16" and item.get("shape") == [128256, 8192],
            "Llama70 BF16 embedding/head mismatch: " + name,
        )
    return len(packed)


def read_safetensors_header(path):
    import json

    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        require(len(prefix) == 8, "Truncated safetensors header: " + path.name)
        header_size = struct.unpack("<Q", prefix)[0]
        require(
            0 < header_size <= 32 * 2**20 and 8 + header_size <= size,
            "Invalid safetensors header size: " + path.name,
        )
        body = stream.read(header_size)
    header = json.loads(body)
    require(isinstance(header, dict), "Invalid safetensors header object")
    header.pop("__metadata__", None)
    ranges = []
    byte_sizes = {
        "BF16": 2,
        "F16": 2,
        "F32": 4,
        "F64": 8,
        "U8": 1,
        "I8": 1,
        "BOOL": 1,
        "F8_E4M3": 1,
        "F8_E5M2": 1,
        "I16": 2,
        "I32": 4,
        "I64": 8,
        "U16": 2,
        "U32": 4,
        "U64": 8,
    }
    for name, item in header.items():
        shape, offsets = item.get("shape"), item.get("data_offsets")
        require(
            isinstance(shape, list) and all(type(n) is int and n >= 0 for n in shape),
            "Invalid tensor shape: " + name,
        )
        require(
            isinstance(offsets, list)
            and len(offsets) == 2
            and all(type(n) is int for n in offsets),
            "Invalid tensor offsets: " + name,
        )
        start, end = offsets
        require(
            0 <= start <= end <= size - 8 - header_size, "Tensor outside shard: " + name
        )
        require(
            item.get("dtype") in byte_sizes
            and end - start == math.prod(shape) * byte_sizes[item["dtype"]],
            "Tensor byte count mismatch: " + name,
        )
        if end > start:
            ranges.append((start, end))
    ranges.sort()
    require(
        all(left[1] <= right[0] for left, right in zip(ranges, ranges[1:])),
        "Overlapping safetensors tensors",
    )
    return header, hashlib.sha256(body).hexdigest()


def validate_source(model_dir):
    model_dir = Path(model_dir)
    for name, expected in METADATA_SHA256.items():
        path = model_dir / name
        require(
            path.is_file() and sha256_file(path) == expected,
            "Pinned Llama70 metadata differs: " + name,
        )
    validate_model_config(read(model_dir / "config.json"))
    quant = read(model_dir / "hf_quant_config.json")["quantization"]
    require(
        quant["quant_algo"] == "NVFP4"
        and quant["group_size"] == 16
        and quant["exclude_modules"] == ["lm_head"],
        "Pinned Llama70 quantization config differs",
    )
    index = read(model_dir / "model.safetensors.index.json")["weight_map"]
    require(set(index.values()) == set(SHARD_SPECS), "Pinned Llama70 shard set differs")
    require(
        {p.name for p in model_dir.glob("*.safetensors")} == set(SHARD_SPECS),
        "Unexpected Llama70 safetensors shards",
    )
    headers, header_hashes = {}, {}
    for name, (expected_size, _) in SHARD_SPECS.items():
        path = model_dir / name
        require(
            path.is_file() and path.stat().st_size == expected_size,
            "Pinned Llama70 shard size differs: " + name,
        )
        current, header_hashes[name] = read_safetensors_header(path)
        require(not set(headers).intersection(current), "Duplicate Llama70 tensor keys")
        require(
            all(index.get(key) == name for key in current),
            "Llama70 index/header disagreement: " + name,
        )
        headers.update(current)
    require(set(headers) == set(index), "Llama70 index references missing tensors")
    count = validate_packed_layout(headers)
    return dict(
        repository=REPOSITORY,
        revision=REVISION,
        metadata_sha256=METADATA_SHA256,
        header_sha256=header_hashes,
        packed_weights=count,
        payload_hashes_verified=False,
    )


def verify_payloads(model_dir, *, memo_dir=None):
    for name, (_, expected) in SHARD_SPECS.items():
        require(
            sha256_file(Path(model_dir) / name, memo_dir=memo_dir) == expected,
            "Pinned Llama70 weight payload differs: " + name,
        )


def validate_generated_checkpoint(checkpoint):
    checkpoint = Path(checkpoint)
    metadata = read(checkpoint / "metadata.json")
    require(
        metadata.get("stage") == "pruning"
        and metadata.get("structured") == "1:4"
        and metadata.get("native_pruner") is True,
        "Llama70 SPR requires a native pruner 1:4 checkpoint",
    )
    headers = {}
    files = sorted(checkpoint.glob("*.safetensors"))
    require(files, "Llama70 generated checkpoint has no shards")
    for path in files:
        current, _ = read_safetensors_header(path)
        require(
            not set(headers).intersection(current),
            "Duplicate generated Llama70 tensor keys",
        )
        headers.update(current)
    return validate_packed_layout(headers)
