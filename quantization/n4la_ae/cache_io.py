"""CPU cache loading and opt-in verified file-hash memoization.

This module imports PyTorch only when tensor/cache operations are requested.
Memory mapping avoids an eager CPU tensor copy; it does not change tensor
values or quantization math. Mappings must use copy-on-write (MAP_PRIVATE).
"""

from __future__ import annotations

import hashlib
import json
import mmap as _mmap
import os
import re
import stat
import struct
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import BinaryIO

_MEMO_STABILITY_NS = 2_000_000_000
_CHUNK_BYTES = 8 << 20
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _fingerprint(st: os.stat_result) -> dict[str, int]:
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("Input must be a regular file")
    return {
        "device": int(st.st_dev),
        "inode": int(st.st_ino),
        "size_bytes": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "ctime_ns": int(st.st_ctime_ns),
    }


def fingerprint_file(path: str | os.PathLike[str]) -> dict[str, int]:
    """Return file identity/change metadata, without persisting its path."""
    return _fingerprint(Path(path).stat())


def _hash_stream(stream: BinaryIO) -> str:
    checksum = hashlib.sha256()
    low_host_memory = os.environ.get("SMS_LOW_HOST_MEMORY") == "1"
    pending_start = stream.tell() if low_host_memory else 0
    position = pending_start

    def retire_read_pages():
        nonlocal pending_start
        if position <= pending_start or not hasattr(os, "posix_fadvise"):
            return
        try:
            os.posix_fadvise(
                stream.fileno(),
                pending_start,
                position - pending_start,
                os.POSIX_FADV_DONTNEED,
            )
        except (OSError, ValueError):
            # Advice is optional; digest and immutable-file checks still apply.
            pass
        pending_start = position

    while chunk := stream.read(_CHUNK_BYTES):
        checksum.update(chunk)
        if low_host_memory:
            position += len(chunk)
            if position - pending_start >= 64 << 20:
                retire_read_pages()
    if low_host_memory:
        retire_read_pages()
    return checksum.hexdigest()


def _unchanged(path: Path, stream: BinaryIO, before: dict[str, int]) -> None:
    if (
        _fingerprint(os.fstat(stream.fileno())) != before
        or fingerprint_file(path) != before
    ):
        raise RuntimeError("Input changed while its SHA256 was being checked")


def _atomic_receipt(path: Path, value: dict) -> None:
    # Unique files avoid collisions between independent readers of one cache.
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=".sha256-",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sha256_file(
    path: str | os.PathLike[str], *, memo_dir: str | os.PathLike[str] | None = None
) -> str:
    """Hash a file, optionally reusing an identity-checked local receipt.

    Memoization is explicitly opt-in. Reuse requires the same device, inode,
    size, nanosecond mtime and ctime. A reusable schema2 receipt must have been
    hashed at least two seconds after its ctime, with a non-future hash start.
    Fresh files rehash until a later hash establishes this stability barrier;
    this avoids immediate metadata timestamp coalescing. Receipts contain the
    fingerprint, hash start and digest, never the input pathname. This is a
    performance aid for immutable inputs, not a signed
    provenance proof: use a trusted private memo directory or omit ``memo_dir``.
    """
    path = Path(path)
    with path.open("rb") as stream:
        before = _fingerprint(os.fstat(stream.fileno()))
        if fingerprint_file(path) != before:
            raise RuntimeError("Input path changed before hashing")
        receipt = None
        if memo_dir is not None:
            folder = Path(memo_dir)
            folder.mkdir(parents=True, exist_ok=True)
            identifier = hashlib.sha256(
                json.dumps(before, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            receipt = folder / (identifier + ".sha256.json")
            try:
                saved = json.loads(receipt.read_text(encoding="utf-8"))
            except (OSError, ValueError, UnicodeError):
                saved = None
            if (
                isinstance(saved, dict)
                and saved.get("schema_version") == 2
                and isinstance(saved.get("hash_started_ns"), int)
                and not isinstance(saved["hash_started_ns"], bool)
                and 0 < saved["hash_started_ns"] <= time.time_ns()
                and saved["hash_started_ns"] - before["ctime_ns"] >= _MEMO_STABILITY_NS
                and saved.get("fingerprint") == before
                and isinstance(saved.get("sha256"), str)
                and _SHA256.fullmatch(saved["sha256"])
            ):
                _unchanged(path, stream, before)
                return saved["sha256"]
        hash_started_ns = time.time_ns()
        checksum = _hash_stream(stream)
        _unchanged(path, stream, before)
        if receipt is not None:
            _atomic_receipt(
                receipt,
                {
                    "schema_version": 2,
                    "fingerprint": before,
                    "sha256": checksum,
                    "hash_started_ns": hash_started_ns,
                },
            )
        return checksum


def load_quant_cache(path: str | os.PathLike[str], *, mmap: bool = True) -> Mapping:
    """Load a tensor/config mapping on CPU using PyTorch's restricted loader.

    ``mmap=True`` avoids eager tensor-storage copies for compatible zip-format
    torch caches. ``mmap=False`` is the explicit eager comparison/fallback path.
    Both use ``weights_only=True``; there is no unsafe pickle fallback. Loading
    a legacy non-zip file with mmap enabled raises PyTorch's normal error so the
    caller must explicitly select eager loading if that format is intended.

    Returned tensors can be modified by callers, but mapped modifications are
    private and must not alter the source cache. This function does not modify
    the loaded payload or apply any quantization operations.
    """
    import torch

    if not isinstance(mmap, bool):
        raise TypeError("mmap must be a bool")
    path = Path(path)
    before = fingerprint_file(path)
    if mmap:
        get_options = getattr(torch.serialization, "get_default_mmap_options", None)
        private = getattr(_mmap, "MAP_PRIVATE", None)
        if get_options is None or private is None:
            raise RuntimeError(
                "Private mmap loading requires a supported PyTorch/POSIX runtime; explicitly use mmap=False for eager loading"
            )
        if get_options() != private:
            raise RuntimeError(
                "Quant-cache mmap loading requires MAP_PRIVATE; MAP_SHARED is not allowed"
            )
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    if fingerprint_file(path) != before:
        raise RuntimeError("Quantization cache changed during loading")
    if not isinstance(payload, Mapping):
        raise TypeError(
            "Quantization cache payload must be a mapping of tensors/configuration"
        )
    return payload


def tensor_payload_digest(payload: object) -> str:
    """Digest a nested dense-tensor/config payload without modifying it.

    Tensor logical bytes, dtype, shape, stride, storage offset and gradient flag
    are included. FP8 values are read as uint8 bytes; NumPy FP8 conversion is
    never requested. Mapping order is ignored; list/tuple identity is retained.
    Sparse and quantized tensor layouts are deliberately rejected rather than
    silently flattening an unsupported representation.
    """
    import torch

    checksum = hashlib.sha256()

    def field(tag: bytes, raw: bytes = b"") -> None:
        checksum.update(tag)
        checksum.update(len(raw).to_bytes(8, "big"))
        checksum.update(raw)

    def primitive_key(key: object) -> bytes:
        if key is None:
            return b"none"
        if isinstance(key, bool):
            return b"bool:" + (b"1" if key else b"0")
        if isinstance(key, int):
            return b"int:" + str(key).encode()
        if isinstance(key, float):
            return b"float:" + struct.pack(">d", key)
        if isinstance(key, str):
            return b"str:" + key.encode("utf-8")
        if isinstance(key, bytes):
            return b"bytes:" + key
        raise TypeError("Payload mapping keys must be primitive values")

    def visit(value: object) -> None:
        if isinstance(value, torch.Tensor):
            if value.layout != torch.strided or value.is_quantized:
                raise TypeError(
                    "Digest supports dense, non-quantized tensor storage only"
                )
            metadata = {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "stride": list(value.stride()),
                "storage_offset": value.storage_offset(),
                "requires_grad": value.requires_grad,
            }
            field(
                b"tensor:",
                json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode(),
            )
            logical = (
                value.detach()
                .cpu()
                .resolve_conj()
                .resolve_neg()
                .contiguous()
                .reshape(-1)
            )
            # The byte view avoids allocating a second tensor-sized Python
            # bytes object when hashing a contiguous CPU cache tensor.
            raw = memoryview(logical.view(torch.uint8).numpy())
            field(b"tensor-bytes:", raw)
        elif isinstance(value, Mapping):
            field(b"mapping:", len(value).to_bytes(8, "big"))
            for key in sorted(value, key=primitive_key):
                field(b"key:", primitive_key(key))
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            field(
                b"list:" if isinstance(value, list) else b"tuple:",
                len(value).to_bytes(8, "big"),
            )
            for item in value:
                visit(item)
        elif value is None:
            field(b"none:")
        elif isinstance(value, bool):
            field(b"bool:", b"1" if value else b"0")
        elif isinstance(value, int):
            field(b"int:", str(value).encode())
        elif isinstance(value, float):
            field(b"float:", struct.pack(">d", value))
        elif isinstance(value, str):
            field(b"str:", value.encode("utf-8"))
        elif isinstance(value, bytes):
            field(b"bytes:", value)
        else:
            raise TypeError("Unsupported payload value: " + type(value).__name__)

    visit(payload)
    return checksum.hexdigest()
