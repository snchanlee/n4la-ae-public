"""CPU-only correctness checks for cache I/O; no model files or GPUs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import mmap
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from n4la_ae import cache_io

_TORCH_PRESENT = importlib.util.find_spec("torch") is not None
if _TORCH_PRESENT:
    import torch


def unsafe_marker(path):
    Path(path).write_text("unsafe pickle was executed")
    return {}


class UnsafePayload:
    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return unsafe_marker, (self.path,)


class HashMemoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="n4la-cache-io-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "input.bin"
        self.path.write_bytes(b"first exact bytes")

    def test_low_host_hash_advice_is_opt_in_and_preserves_exact_bytes(self):
        body = b"low-host exact input bytes\0" * 10000
        self.path.write_bytes(body)
        original = cache_io.fingerprint_file(self.path)
        expected = hashlib.sha256(body).hexdigest()
        for enabled in ("0", "1"):
            with (
                self.subTest(enabled=enabled),
                mock.patch.dict(os.environ, SMS_LOW_HOST_MEMORY=enabled),
                mock.patch.object(
                    os, "posix_fadvise", wraps=os.posix_fadvise
                ) as advice,
            ):
                self.assertEqual(cache_io.sha256_file(self.path), expected)
                self.assertEqual(advice.call_count, int(enabled))
                if enabled == "1":
                    self.assertEqual(
                        advice.call_args.args[1:],
                        (0, len(body), os.POSIX_FADV_DONTNEED),
                    )
        self.assertEqual(cache_io.fingerprint_file(self.path), original)
        self.assertEqual(self.path.read_bytes(), body)

    def test_low_host_hash_still_rejects_changed_input_and_invalidates_memo(self):
        folder = self.root / "low-host-memo"
        time.sleep(2.02)
        with mock.patch.dict(os.environ, SMS_LOW_HOST_MEMORY="1"):
            first = cache_io.sha256_file(self.path, memo_dir=folder)
            with mock.patch.object(
                cache_io,
                "_hash_stream",
                side_effect=AssertionError("memo should be reused"),
            ):
                self.assertEqual(
                    cache_io.sha256_file(self.path, memo_dir=folder), first
                )
            old = self.path.stat()
            self.path.write_bytes(b"other exact bytes")
            os.utime(self.path, ns=(old.st_atime_ns, old.st_mtime_ns))
            self.assertNotEqual(cache_io.sha256_file(self.path, memo_dir=folder), first)

    def test_low_host_advice_failure_cannot_change_digest(self):
        expected = hashlib.sha256(self.path.read_bytes()).hexdigest()
        with (
            mock.patch.dict(os.environ, SMS_LOW_HOST_MEMORY="1"),
            mock.patch.object(os, "posix_fadvise", side_effect=OSError("unsupported")),
        ):
            self.assertEqual(cache_io.sha256_file(self.path), expected)

    def test_opt_in_memo_reuses_only_matching_identity(self):
        folder = self.root / "memo"
        time.sleep(2.02)
        first = cache_io.sha256_file(self.path, memo_dir=folder)
        self.assertEqual(first, hashlib.sha256(self.path.read_bytes()).hexdigest())
        with mock.patch.object(
            cache_io, "_hash_stream", side_effect=AssertionError("unexpected rehash")
        ):
            self.assertEqual(cache_io.sha256_file(self.path, memo_dir=folder), first)
        saved = json.loads(next(folder.glob("*.json")).read_text())
        self.assertEqual(saved["schema_version"], 2)
        self.assertGreaterEqual(
            saved["hash_started_ns"] - saved["fingerprint"]["ctime_ns"], 2_000_000_000
        )
        self.assertEqual(saved["fingerprint"], cache_io.fingerprint_file(self.path))
        self.assertNotIn(str(self.path), json.dumps(saved))
        # Same byte length and restored mtime still changes ctime.
        old = self.path.stat()
        self.path.write_bytes(b"other exact bytes")
        os.utime(self.path, ns=(old.st_atime_ns, old.st_mtime_ns))
        with mock.patch.object(
            cache_io, "_hash_stream", wraps=cache_io._hash_stream
        ) as compute:
            second = cache_io.sha256_file(self.path, memo_dir=folder)
        self.assertEqual(compute.call_count, 1)
        self.assertNotEqual(first, second)

    def test_without_memo_always_hashes_and_corrupt_receipt_rehashes(self):
        with mock.patch.object(
            cache_io, "_hash_stream", wraps=cache_io._hash_stream
        ) as compute:
            cache_io.sha256_file(self.path)
            cache_io.sha256_file(self.path)
        self.assertEqual(compute.call_count, 2)
        folder = self.root / "memo"
        time.sleep(2.02)
        expected = cache_io.sha256_file(self.path, memo_dir=folder)
        next(folder.glob("*.json")).write_text("not JSON")
        with mock.patch.object(
            cache_io, "_hash_stream", wraps=cache_io._hash_stream
        ) as compute:
            self.assertEqual(cache_io.sha256_file(self.path, memo_dir=folder), expected)
        self.assertEqual(compute.call_count, 1)
        self.assertFalse(list(folder.glob("*.tmp")))

    def test_fresh_identical_metadata_rehashes_changed_bytes(self):
        folder = self.root / "memo"
        frozen = cache_io.fingerprint_file(self.path)
        # Simulate the observed filesystem coalescing ctime and restored mtime.
        with mock.patch.object(cache_io, "_fingerprint", return_value=frozen):
            first = cache_io.sha256_file(self.path, memo_dir=folder)
            old = self.path.stat()
            self.path.write_bytes(b"other exact bytes")
            os.utime(self.path, ns=(old.st_atime_ns, old.st_mtime_ns))
            with mock.patch.object(
                cache_io, "_hash_stream", wraps=cache_io._hash_stream
            ) as compute:
                second = cache_io.sha256_file(self.path, memo_dir=folder)
        self.assertEqual(compute.call_count, 1)
        self.assertNotEqual(first, second)
        self.assertEqual(second, hashlib.sha256(b"other exact bytes").hexdigest())

    def test_fresh_receipt_needs_a_later_mature_hash_before_reuse(self):
        folder = self.root / "memo"
        expected = cache_io.sha256_file(self.path, memo_dir=folder)
        time.sleep(2.02)
        # Merely aging a receipt created during the unstable interval is insufficient.
        with mock.patch.object(
            cache_io, "_hash_stream", wraps=cache_io._hash_stream
        ) as compute:
            self.assertEqual(cache_io.sha256_file(self.path, memo_dir=folder), expected)
        self.assertEqual(compute.call_count, 1)
        with mock.patch.object(
            cache_io,
            "_hash_stream",
            side_effect=AssertionError("mature receipt should reuse"),
        ):
            self.assertEqual(cache_io.sha256_file(self.path, memo_dir=folder), expected)

    def test_old_missing_and_future_timestamps_are_not_reused(self):
        folder = self.root / "memo"
        time.sleep(2.02)
        expected = cache_io.sha256_file(self.path, memo_dir=folder)
        receipt = next(folder.glob("*.json"))
        valid = json.loads(receipt.read_text())
        cases = [
            dict(valid, schema_version=1),
            {k: v for k, v in valid.items() if k != "hash_started_ns"},
            dict(valid, hash_started_ns=time.time_ns() + 60_000_000_000),
            dict(valid, hash_started_ns=True),
        ]
        for saved in cases:
            receipt.write_text(json.dumps(saved))
            with mock.patch.object(
                cache_io, "_hash_stream", wraps=cache_io._hash_stream
            ) as compute:
                self.assertEqual(
                    cache_io.sha256_file(self.path, memo_dir=folder), expected
                )
            self.assertEqual(compute.call_count, 1)

    def test_changed_during_hash_is_rejected(self):
        real = cache_io._hash_stream

        def mutate(stream):
            answer = real(stream)
            self.path.write_bytes(b"changed during hashing")
            return answer

        with mock.patch.object(cache_io, "_hash_stream", side_effect=mutate):
            with self.assertRaisesRegex(RuntimeError, "changed"):
                cache_io.sha256_file(self.path, memo_dir=self.root / "memo")
        self.assertFalse(list((self.root / "memo").glob("*.json")))


@unittest.skipUnless(_TORCH_PRESENT, "PyTorch is required for tensor-cache tests")
class TensorCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="n4la-tensor-cache-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "tensor.pt"
        base = torch.arange(48, dtype=torch.float32).reshape(6, 8)
        self.payload = {
            "weight": base[1:, 1::2],
            "scalar": torch.tensor(2.5),
            "bf16": base.to(torch.bfloat16),
            "flags": torch.tensor([True, False]),
            "config": {
                "format": "synthetic",
                "bits": 4,
                "enabled": True,
                "axes": [0, -1],
                "options": (None, 0.25),
            },
        }
        if hasattr(torch, "float8_e4m3fn"):
            self.payload["fp8"] = (base / 16).to(torch.float8_e4m3fn)
        torch.save(self.payload, self.path)

    def test_eager_and_private_mmap_are_exact(self):
        old_hash = cache_io.sha256_file(self.path)
        eager = cache_io.load_quant_cache(self.path, mmap=False)
        mapped = cache_io.load_quant_cache(self.path)
        self.assertEqual(
            cache_io.tensor_payload_digest(eager),
            cache_io.tensor_payload_digest(mapped),
        )
        self.assertEqual(
            tuple(eager["weight"].stride()), tuple(mapped["weight"].stride())
        )
        self.assertEqual(
            eager["weight"].storage_offset(), mapped["weight"].storage_offset()
        )
        self.assertEqual(old_hash, cache_io.sha256_file(self.path))
        # A changed FP8 bit must affect the digest, without using float8 numpy support.
        if "fp8" in eager:
            before = cache_io.tensor_payload_digest(eager)
            eager["fp8"].view(torch.uint8).reshape(-1)[0] ^= 1
            self.assertNotEqual(before, cache_io.tensor_payload_digest(eager))

    def test_mapped_writes_do_not_change_source(self):
        before = cache_io.sha256_file(self.path)
        mapped = cache_io.load_quant_cache(self.path)
        old_value = mapped["weight"][0, 0].item()
        mapped["weight"][0, 0] = -999
        self.assertEqual(before, cache_io.sha256_file(self.path))
        loaded = cache_io.load_quant_cache(self.path, mmap=False)
        self.assertEqual(loaded["weight"][0, 0].item(), old_value)

    def test_rejects_non_mapping_and_unsafe_pickle(self):
        torch.save(torch.tensor([1]), self.root / "nonmapping.pt")
        with self.assertRaisesRegex(TypeError, "mapping"):
            cache_io.load_quant_cache(self.root / "nonmapping.pt")
        marker = self.root / "marker.txt"
        torch.save(UnsafePayload(marker), self.root / "unsafe.pt")
        for enabled in (True, False):
            with self.assertRaises(Exception):
                cache_io.load_quant_cache(self.root / "unsafe.pt", mmap=enabled)
        self.assertFalse(marker.exists())

    def test_shared_mapping_option_is_rejected_and_not_changed(self):
        with torch.serialization.set_default_mmap_options(mmap.MAP_SHARED):
            with self.assertRaisesRegex(RuntimeError, "MAP_PRIVATE"):
                cache_io.load_quant_cache(self.path)
            self.assertEqual(
                torch.serialization.get_default_mmap_options(), mmap.MAP_SHARED
            )
        self.assertEqual(
            torch.serialization.get_default_mmap_options(), mmap.MAP_PRIVATE
        )

    def test_legacy_format_requires_explicit_eager_path(self):
        legacy = self.root / "legacy.pt"
        # Legacy PyTorch serialization does not consistently support FP8
        # storage; test the explicit format fallback with ordinary tensors.
        payload = {
            "weight": torch.arange(8, dtype=torch.float32),
            "config": {"bits": 4},
        }
        torch.save(payload, legacy, _use_new_zipfile_serialization=False)
        with self.assertRaises(RuntimeError):
            cache_io.load_quant_cache(legacy)
        self.assertEqual(
            cache_io.tensor_payload_digest(
                cache_io.load_quant_cache(legacy, mmap=False)
            ),
            cache_io.tensor_payload_digest(payload),
        )


if __name__ == "__main__":
    unittest.main()
