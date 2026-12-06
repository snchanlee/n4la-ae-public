"""CPU-only CT NVFP4 adapters; no requantization of packed codes.

Fused scale rebasing is the numeric transformation in the preserved
scripts/export_spr_compressed_nvfp4.py. FP8 rounding during rebasing is retained.
"""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path

from .common import read, require, write


def source_shards(source):
    source = Path(source)
    index = source / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(read(index)["weight_map"].values()))
        require(all(Path(n).name == n for n in names), "Unsafe shard filename")
        return [source / n for n in names]
    require((source / "model.safetensors").is_file(), "Missing source safetensors")
    return [source / "model.safetensors"]


def ct_to_native_state(state):
    """Invert the CT global DIVISOR exactly once; retain packed U8 nibbles."""
    import torch

    result = {}
    for key, value in state.items():
        if key.endswith(".weight_packed"):
            require(
                value.dtype == torch.uint8 and value.ndim == 2,
                f"Expected U8 packed matrix: {key}",
            )
            key = key[: -len("_packed")]
        elif key.endswith(".weight_global_scale"):
            require(
                value.numel() == 1
                and bool(torch.isfinite(value).all())
                and float(value.reshape(())) > 0,
                f"Invalid CT global divisor: {key}",
            )
            key = key[: -len(".weight_global_scale")] + ".weight_scale_2"
            value = value.float().reciprocal()
        result[key] = value.contiguous()
    return result


def convert_ct_to_native(source, output, *, expected_weights=None):
    """Write a new SMS native checkpoint, one CPU shard at a time.

    Caller publishes output atomically and records input/output hashes. Source
    files are only read. No device other than CPU is used.
    """
    import torch
    from safetensors.torch import load_file, save_file

    source, output = Path(source), Path(output)
    require(not output.exists(), "Conversion output already exists")
    require(source.resolve() != output.resolve(), "Source/output collision")
    output.mkdir(parents=True)
    weight_names, scale_names, scale2_names = set(), set(), set()
    weight_shapes, scale_shapes = {}, {}
    for i, shard in enumerate(source_shards(source)):
        state = ct_to_native_state(load_file(str(shard), device="cpu"))
        for key, value in state.items():
            if key.endswith(".weight") and value.dtype == torch.uint8:
                prefix = key[: -len(".weight")]
                weight_names.add(prefix)
                weight_shapes[prefix] = tuple(value.shape)
            elif key.endswith(".weight_scale"):
                require(
                    value.dtype == torch.float8_e4m3fn,
                    f"Expected FP8 E4M3 block scales: {key}",
                )
                require(
                    bool(torch.isfinite(value.float()).all())
                    and bool((value.float() >= 0).all()),
                    f"Invalid block scales: {key}",
                )
                prefix = key[: -len(".weight_scale")]
                scale_names.add(prefix)
                scale_shapes[prefix] = tuple(value.shape)
            elif key.endswith(".weight_scale_2"):
                scale2_names.add(key[: -len(".weight_scale_2")])
        save_file(state, str(output / f"weights-{i:05d}.safetensors"))
        del state
    require(
        bool(weight_names) and weight_names == scale_names == scale2_names,
        "Incomplete native packed weight/scale triplets",
    )
    for prefix, (rows, packed_columns) in weight_shapes.items():
        require(
            packed_columns % 8 == 0
            and scale_shapes[prefix] == (rows, packed_columns // 8),
            f"Expected group16 scale geometry: {prefix}",
        )
    if expected_weights is not None:
        require(len(weight_names) == expected_weights, "Unexpected packed weight count")
    write(
        output / "metadata.json",
        dict(
            storage="nvfp4_packed",
            block_size=16,
            scale_dtype="float8_e4m3fn",
            scale2_dtype="float32",
            packed_weight_count=len(weight_names),
            source_model=str(source),
            quant_method="nvidia_nvfp4",
            stage="quantization",
            conversion="CT global divisor inverted once; packed codes unchanged",
        ),
    )
    return output


def _native_locations(pruned):
    from safetensors import safe_open

    locations = {}
    for shard in sorted(Path(pruned).glob("weights-*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                require(key not in locations, f"Duplicate native tensor: {key}")
                locations[key] = shard
    require(bool(locations), "Missing generated native shards")
    return locations


def fused_scale_plan(locations):
    """Return small CPU replacement scales, using the original max/rebase math."""
    from safetensors import safe_open

    groups, replacements = {}, {}
    pattern = re.compile(
        r"^(.*)\.(q_proj|k_proj|v_proj|gate_proj|up_proj)\.weight_scale_2$"
    )

    def get(key):
        with safe_open(str(locations[key]), framework="pt", device="cpu") as handle:
            return handle.get_tensor(key)

    for key in locations:
        match = pattern.match(key)
        if match:
            prefix, role = match.groups()
            group = "qkv" if role in {"q_proj", "k_proj", "v_proj"} else "gate_up"
            groups.setdefault((prefix, group), []).append(role)
    expected = {
        "qkv": {"q_proj", "k_proj", "v_proj"},
        "gate_up": {"gate_proj", "up_proj"},
    }
    for (prefix, group), roles in groups.items():
        require(
            set(roles) == expected[group], f"Incomplete fused group: {prefix}.{group}"
        )
        scale2 = {role: get(f"{prefix}.{role}.weight_scale_2") for role in roles}
        require(
            all(
                s.numel() == 1
                and math.isfinite(float(s.reshape(())))
                and float(s.reshape(())) > 0
                for s in scale2.values()
            ),
            "Invalid native global scale",
        )
        common = max(float(s.reshape(())) for s in scale2.values())
        for role in roles:
            import torch

            base = f"{prefix}.{role}"
            scale = get(base + ".weight_scale")
            rebased = scale.float() * (scale2[role].float() / common)
            replacements[base + ".weight_scale"] = rebased.to(scale.dtype).contiguous()
            replacements[base + ".weight_scale_2"] = torch.full_like(
                scale2[role], common
            )
    return replacements, len(groups)


def export_fused_ct(
    source, pruned, output, *, expected_weights=448, expected_groups=128
):
    """Overlay generated native weights on CT; preserve activation metadata."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    source, pruned, output = Path(source), Path(pruned), Path(output)
    require(not output.exists(), "Export output already exists")
    require(
        output.resolve() not in {source.resolve(), pruned.resolve()},
        "Source/output collision",
    )
    meta = read(pruned / "metadata.json")
    require(
        meta.get("stage") == "pruning" and meta.get("structured") == "1:4",
        "Export requires our completed SPR-1:4 pruner output",
    )
    locations = _native_locations(pruned)
    rebased, groups = fused_scale_plan(locations)
    require(groups == expected_groups, "Unexpected fused group count")
    output.mkdir(parents=True)
    shards = source_shards(source)
    for file in source.iterdir():
        if file.is_file() and file not in shards and file.name != "spr_export.json":
            shutil.copy2(file, output / file.name)
    replaced, weights = set(), 0
    for shard in shards:
        state = load_file(str(shard), device="cpu")
        for key, value in list(state.items()):
            if key.endswith(".weight_packed"):
                mapped = key[: -len("_packed")]
                weights += 1
            elif key.endswith(".weight_global_scale"):
                mapped = key[: -len(".weight_global_scale")] + ".weight_scale_2"
            elif key.endswith(".weight_scale"):
                mapped = key
            else:
                continue
            require(mapped in locations, f"Missing generated SPR tensor: {mapped}")
            if mapped in rebased:
                replacement = rebased[mapped]
            else:
                with safe_open(
                    str(locations[mapped]), framework="pt", device="cpu"
                ) as handle:
                    replacement = handle.get_tensor(mapped)
            if key.endswith(".weight_global_scale"):
                require(
                    replacement.numel() == 1
                    and bool(torch.isfinite(replacement).all())
                    and float(replacement.reshape(())) > 0,
                    "Invalid native global scale",
                )
                replacement = replacement.float().reciprocal().reshape(value.shape)
            require(replacement.shape == value.shape, f"Export shape mismatch: {key}")
            state[key] = replacement.to(value.dtype).contiguous()
            replaced.add(mapped)
        save_file(state, str(output / shard.name))
        del state
    require(
        weights == expected_weights and len(replaced) == 3 * expected_weights,
        "Incomplete generated weight overlay",
    )
    report = dict(
        source=str(source),
        pruned=str(pruned),
        output=str(output),
        packed_weight_count=weights,
        replaced_tensor_count=len(replaced),
        aligned_fused_group_count=groups,
        activation_quantization="preserved from source",
        historical_checkpoint_identity_established=False,
        generation_label="controlled_regeneration_with_our_pruner",
    )
    write(output / "spr_export.json", report)
    return report
