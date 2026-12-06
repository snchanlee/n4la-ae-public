"""Packed checkpoint I/O helpers for safetensors and legacy torch weights."""

import json
import os
from pathlib import Path
import uuid
from concurrent.futures import ThreadPoolExecutor

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .fp4 import BLOCK_SIZE
from .nvfp4 import (
    FP8_SCALE_DTYPE,
    PACKED_STORAGE,
    dequantize_packed_state_dict,
    pack_fp4_weight,
    packed_weight_scale2_key,
    packed_weight_scale_key,
    state_dict_has_packed_weights,
)


def low_host_io_enabled():
    """Explicit opt-in; legacy checkpoint I/O stays unchanged by default."""
    return os.environ.get("SMS_LOW_HOST_MEMORY") == "1"


def _retire_completed_file_cache(path):
    """Strict cache retirement for our completed shard, never a global drop."""
    if os.environ.get("SMS_FADVISE_DONTNEED", "1") == "0":
        raise RuntimeError("Low-host I/O requires file-specific cache retirement")
    if not hasattr(os, "posix_fadvise"):
        raise RuntimeError("Low-host I/O requires Linux posix_fadvise")
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


class StreamingCheckpointWriter:
    """Serialize CPU tensors in bounded shards, publishing only after success.

    An individual tensor can exceed the shard target (e.g. a BF16 embedding).
    Such a tensor is written alone; tensors are never split or re-quantized.
    """

    def __init__(self, output_dir, name, metadata, max_shard_bytes=None):
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("Checkpoint name must be a single directory name")
        self.target = Path(output_dir) / name
        if self.target.exists():
            raise FileExistsError("Streaming export requires a fresh checkpoint path")
        self.limit = int(max_shard_bytes or os.environ.get(
            "SMS_LOW_HOST_IO_SHARD_BYTES", str(1 << 30)
        ))
        if self.limit <= 0:
            raise ValueError("Shard byte limit must be positive")
        self.metadata = metadata
        self.stage = self.target.with_name("." + name + ".streaming-" + uuid.uuid4().hex)
        self.stage.mkdir(parents=True, mode=0o700)
        self.buffer = {}
        self.buffer_bytes = 0
        self.dtypes = {}
        self.shards = []
        self.total_bytes = 0

    def add(self, key, tensor):
        if key in self.dtypes:
            raise ValueError("Duplicate exported tensor: " + key)
        value = tensor.detach().cpu().contiguous()
        size = value.numel() * value.element_size()
        if self.buffer and self.buffer_bytes + size > self.limit:
            self.flush()
        self.dtypes[key] = value.dtype
        self.buffer[key] = value
        self.buffer_bytes += size
        if self.buffer_bytes >= self.limit:
            self.flush()

    @property
    def packed_weight_count(self):
        return sum(
            key.endswith(".weight") and dtype == torch.uint8
            and packed_weight_scale_key(key) in self.dtypes
            and packed_weight_scale2_key(key) in self.dtypes
            for key, dtype in self.dtypes.items()
        )

    def flush(self):
        if not self.buffer:
            return
        path = self.stage / f"weights-{len(self.shards):05d}.safetensors"
        save_file(self.buffer, str(path))
        _retire_completed_file_cache(path)
        self.shards.append(path.name)
        self.total_bytes += path.stat().st_size
        self.buffer.clear()
        self.buffer_bytes = 0

    def __enter__(self):
        return self

    def __exit__(self, typ, value, traceback):
        if typ is not None:
            self.buffer.clear()
            self.buffer_bytes = 0
            return False
        self.flush()
        if not self.shards:
            raise ValueError("Cannot publish an empty checkpoint")
        path = self.stage / "metadata.json"
        with path.open("w") as stream:
            json.dump(dict(self.metadata or {}), stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        if self.target.exists():
            raise FileExistsError("Checkpoint appeared during streaming export")
        self.stage.rename(self.target)
        print(f"  Saved {self.target.name} -> {self.target}/ "
              f"({len(self.shards)} bounded shards, {self.total_bytes / 1e9:.2f}GB)")
        return False


def fadvise_dontneed(path):
    """Ask the kernel to evict a just-read/written checkpoint file cache.

    Large safetensors writes can leave tens or hundreds of GB in the cgroup's
    page cache. The tensors are already materialized or persisted, so keeping
    those file pages hot hurts concurrent SMS jobs more than it helps.
    """
    if os.environ.get("SMS_FADVISE_DONTNEED", "1") == "0":
        return
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        return


def _checkpoint_shard_files(checkpoint_dir):
    if not os.path.isdir(checkpoint_dir):
        return []
    return sorted(
        f for f in os.listdir(checkpoint_dir)
        if f.endswith(".safetensors")
    )


def resolve_checkpoint_dir(path_or_dir):
    """Resolve a checkpoint directory from a dir, shard path, or metadata path."""
    if not path_or_dir:
        raise ValueError("Checkpoint path is required.")

    path = os.path.abspath(path_or_dir)
    if os.path.isdir(path):
        return path
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")

    name = os.path.basename(path)
    if (
        name == "metadata.json"
        or name == "weights.pt"
        or name.endswith(".safetensors")
    ):
        return os.path.dirname(path)

    raise ValueError(
        f"Unsupported checkpoint path: {path}. "
        "Pass a checkpoint directory, metadata.json, safetensors shard, or weights.pt."
    )


def checkpoint_name(path_or_dir):
    """Best-effort checkpoint label derived from the resolved directory name."""
    return os.path.basename(resolve_checkpoint_dir(path_or_dir))


def _load_sharded_state_dict(checkpoint_dir):
    """Load all safetensors shards or legacy weights.pt from a checkpoint dir."""
    shard_files = _checkpoint_shard_files(checkpoint_dir)
    pt_path = os.path.join(checkpoint_dir, "weights.pt")
    if not shard_files and not os.path.exists(pt_path):
        return None

    if shard_files:
        skip_internals = os.environ.get("SMS_KEEP_NVFP4_INTERNALS") != "1"
        key_dtype = {}
        if skip_internals:
            for shard_file in shard_files:
                shard_path = os.path.join(checkpoint_dir, shard_file)
                with safe_open(shard_path, framework="pt", device="cpu") as handle:
                    for key in handle.keys():
                        key_dtype[key] = handle.get_slice(key).get_dtype()

        def _is_leaked_nvfp4_internal(key):
            if not skip_internals:
                return False
            if key.endswith(".packed_w") or key.endswith("._codebook_fp32"):
                return True
            if key.endswith(".scale"):
                base = key[:-len(".scale")]
                return key_dtype.get(base + ".weight") == "U8"
            return False

        state_dict = {}
        if low_host_io_enabled():
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Low-host checkpoint loading requires exactly one visible CUDA GPU")
            if os.environ.get("NVFP4_PIN") == "1":
                raise RuntimeError("Low-host checkpoint loading forbids full-source pinned CPU copies")
            for shard_file in shard_files:
                shard_path = os.path.join(checkpoint_dir, shard_file)
                shard = load_file(shard_path, device="cuda:0")
                if skip_internals:
                    shard = {key: value for key, value in shard.items()
                             if not _is_leaked_nvfp4_internal(key)}
                state_dict.update(shard)
                del shard
                torch.cuda.synchronize(0)
                _retire_completed_file_cache(shard_path)
            return state_dict
        for shard_file in shard_files:
            shard_path = os.path.join(checkpoint_dir, shard_file)
            if not skip_internals:
                state_dict.update(load_file(shard_path, device="cpu"))
                continue
            with safe_open(shard_path, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if _is_leaked_nvfp4_internal(key):
                        continue
                    state_dict[key] = handle.get_tensor(key)
        return state_dict

    return torch.load(pt_path, map_location="cpu", weights_only=True)


def _load_metadata(checkpoint_dir):
    meta_path = os.path.join(checkpoint_dir, "metadata.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path) as f:
        return json.load(f)


def read_checkpoint_metadata(path_or_dir):
    """Read checkpoint metadata.json when present."""
    return _load_metadata(resolve_checkpoint_dir(path_or_dir))


def list_checkpoint_tensor_keys(path_or_dir, include_auxiliary=True):
    """List stored tensor keys without materializing full checkpoint tensors."""
    checkpoint_dir = resolve_checkpoint_dir(path_or_dir)
    shard_files = _checkpoint_shard_files(checkpoint_dir)
    pt_path = os.path.join(checkpoint_dir, "weights.pt")

    keys = []
    if shard_files:
        for shard_file in shard_files:
            shard_path = os.path.join(checkpoint_dir, shard_file)
            with safe_open(shard_path, framework="pt", device="cpu") as handle:
                keys.extend(list(handle.keys()))
    elif os.path.exists(pt_path):
        keys = list(torch.load(pt_path, map_location="cpu", weights_only=True).keys())

    keys = sorted(set(keys))
    if include_auxiliary:
        return keys

    filtered = []
    for key in keys:
        if key.endswith(".weight_scale") or key.endswith(".weight_scale_2"):
            continue
        filtered.append(key)
    return filtered


def list_checkpoint_weight_keys(path_or_dir):
    """List logical model weights, collapsing packed weight auxiliaries."""
    keys = list_checkpoint_tensor_keys(path_or_dir, include_auxiliary=True)
    logical = []
    seen = set()

    for key in keys:
        if key.endswith(".weight_scale_2"):
            base = key[:-8]
        elif key.endswith(".weight_scale"):
            base = key[:-6]
        else:
            base = key

        if base in seen:
            continue
        seen.add(base)
        logical.append(base)

    return sorted(logical)


def save_state_dict(state_dict, output_dir, name, metadata=None, pack_weights=None,
                    block_scales=None, enforce_1q=False, quarter=4,
                    keep_shift_add=1):
    """Save a state dict as a checkpoint directory, packing requested weights.

    ``block_scales`` is an optional dict mapping weight keys to per-block PSRO
    scales (shape ``[out_features, n_blocks]``).  When provided, the scale is
    passed to ``pack_fp4_weight`` to avoid lossy scale recomputation.
    ``enforce_1q`` should be set only by structurally pruned save paths.
    """
    from tqdm.auto import tqdm

    checkpoint_dir = os.path.join(output_dir, name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    # Remove stale weight shards from previous saves (different shard count)
    import glob as _glob
    for old_shard in _glob.glob(os.path.join(checkpoint_dir, "weights-*.safetensors")):
        os.remove(old_shard)
    pack_weights = set(pack_weights or [])
    block_scales = block_scales or {}

    by_device = {}
    items = list(state_dict.items())
    for key, value in tqdm(items, desc=f"  Preparing {name}", leave=False):
        dev = str(value.device)
        shard = by_device.setdefault(dev, {})
        if key in pack_weights:
            bs_key = block_scales.get(key)
            packed, scale, scale2 = pack_fp4_weight(
                value, bs=BLOCK_SIZE, block_scale=bs_key,
                enforce_1q=enforce_1q, quarter=quarter,
                keep_shift_add=keep_shift_add,
            )
            shard[key] = packed.cpu().contiguous()
            shard[packed_weight_scale_key(key)] = scale.cpu().contiguous()
            shard[packed_weight_scale2_key(key)] = scale2.cpu().contiguous()
            continue
        shard[key] = value.cpu().contiguous()

    def _save_shard(_dev_key, tensors, shard_path):
        save_file(tensors, shard_path)
        fadvise_dontneed(shard_path)

    shard_paths = []
    futures = []
    with ThreadPoolExecutor(max_workers=max(len(by_device), 1)) as pool:
        for i, (dev_key, tensors) in enumerate(by_device.items()):
            shard_path = os.path.join(checkpoint_dir, f"weights-{i:05d}.safetensors")
            shard_paths.append(shard_path)
            futures.append(pool.submit(_save_shard, dev_key, tensors, shard_path))
        for future in tqdm(futures, desc=f"  Writing {name}", leave=False):
            future.result()

    if metadata or pack_weights:
        metadata = dict(metadata or {})
        if pack_weights:
            metadata.update({
                "storage": PACKED_STORAGE,
                "block_size": BLOCK_SIZE,
                "scale_dtype": str(FP8_SCALE_DTYPE).replace("torch.", ""),
                "scale2_dtype": "float32",
                "packed_weight_count": len(pack_weights),
            })
        with open(os.path.join(checkpoint_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

    total_sz = sum(os.path.getsize(path) for path in shard_paths) / 1e9
    print(f"  Saved {name} -> {checkpoint_dir}/ ({len(shard_paths)} shards, {total_sz:.2f}GB)")


def load_raw_checkpoint(path_or_dir):
    """Load checkpoint tensors exactly as stored on disk."""
    checkpoint_dir = resolve_checkpoint_dir(path_or_dir)
    state_dict = _load_sharded_state_dict(checkpoint_dir)
    if state_dict is None:
        return None, None, checkpoint_dir
    meta = _load_metadata(checkpoint_dir)
    return state_dict, meta, checkpoint_dir


def load_checkpoint(path_or_dir):
    """Load checkpoint tensors for dense use, dequantizing packed NVFP4 weights."""
    state_dict, meta, checkpoint_dir = load_raw_checkpoint(path_or_dir)
    if state_dict is None:
        return None, None, checkpoint_dir

    if state_dict_has_packed_weights(state_dict):
        bs = int(meta.get("block_size", BLOCK_SIZE)) if meta else BLOCK_SIZE
        state_dict = dequantize_packed_state_dict(state_dict, dtype=torch.bfloat16, bs=bs)

    print(f"  Loaded checkpoint <- {checkpoint_dir}/")
    return state_dict, meta, checkpoint_dir


def load_raw_state_dict(output_dir, name):
    """Backward-compatible wrapper around load_raw_checkpoint()."""
    state_dict, meta, _checkpoint_dir = load_raw_checkpoint(os.path.join(output_dir, name))
    return state_dict, meta


def load_state_dict(output_dir, name):
    """Backward-compatible wrapper around load_checkpoint()."""
    state_dict, meta, _checkpoint_dir = load_checkpoint(os.path.join(output_dir, name))
    return state_dict, meta
