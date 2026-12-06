"""Exact-value and publication contracts for opt-in large-model storage."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from safetensors.torch import load_file, save_file

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
sys.path.insert(0, str(RUNTIME))
from sms.pruning.packed_weights import _model_export_packed_state_dict
from sms.utils import io
from sms.utils.nvfp4 import pack_fp4_weight
from sms.utils.nvfp4_fast_load import _initial_combined_scale, _low_host_mode
from sms.utils.nvfp4_trainable import NVFP4PackedLinear


class LargeStorage(unittest.TestCase):
    def make_model(self):
        torch.manual_seed(17)
        model = torch.nn.Module()
        packed, scale, scale2 = pack_fp4_weight(torch.randn(4, 32))
        model.packed = NVFP4PackedLinear(packed, scale, scale2)
        model.plain = torch.nn.Linear(8, 3, bias=True, dtype=torch.bfloat16)
        model.embedding = torch.nn.Embedding(13, 8, dtype=torch.bfloat16)
        model.register_buffer("counter", torch.tensor([3], dtype=torch.int64))
        return model

    def assert_tensor_bytes_equal(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(
            torch.equal(
                actual.reshape(-1).view(torch.uint8),
                expected.reshape(-1).view(torch.uint8),
            )
        )

    def test_streamed_native_export_is_byte_exact_and_reloadable(self):
        model = self.make_model()
        legacy = _model_export_packed_state_dict(model)
        with tempfile.TemporaryDirectory() as temporary:
            metadata = {"storage": "nvfp4_packed", "custom": "preserved"}
            with io.StreamingCheckpointWriter(
                temporary, "new", metadata, 128
            ) as writer:
                _model_export_packed_state_dict(model, emit=writer.add)
                metadata["packed_weight_count"] = writer.packed_weight_count
                self.assertFalse((Path(temporary) / "new").exists())
                self.assertLess(writer.buffer_bytes, 128)
            target = Path(temporary) / "new"
            shards = sorted(target.glob("*.safetensors"))
            self.assertGreater(len(shards), 1)
            with mock.patch.dict(os.environ, {"SMS_LOW_HOST_MEMORY": "0"}):
                loaded, restored_meta, _ = io.load_raw_checkpoint(target)
            self.assertEqual(set(loaded), set(legacy))
            for key in legacy:
                self.assert_tensor_bytes_equal(loaded[key], legacy[key])
            self.assertEqual(restored_meta, {**metadata, "packed_weight_count": 1})

    def test_failed_stream_never_publishes_checkpoint_or_overwrites_existing(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with io.StreamingCheckpointWriter(temporary, "new", {}, 16) as writer:
                    writer.add("first", torch.arange(32))
                    raise RuntimeError("interrupted")
            self.assertFalse((Path(temporary) / "new").exists())
            self.assertTrue(list(Path(temporary).glob(".new.streaming-*")))
            (Path(temporary) / "existing").mkdir()
            with self.assertRaises(FileExistsError):
                io.StreamingCheckpointWriter(temporary, "existing", {})

    def test_direct_load_retires_each_completed_shard_after_sync(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            save_file(
                {"a.weight": torch.arange(16, dtype=torch.uint8).reshape(2, 8)},
                str(target / "a.safetensors"),
            )
            save_file(
                {"b": torch.tensor([1.25], dtype=torch.bfloat16)},
                str(target / "b.safetensors"),
            )
            events = []

            def cpu_fixture(path, device):
                self.assertEqual(device, "cuda:0")
                events.append(("load", Path(path).name))
                return load_file(path, device="cpu")

            with (
                mock.patch.dict(
                    os.environ, {"SMS_LOW_HOST_MEMORY": "1", "NVFP4_PIN": "0"}
                ),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "device_count", return_value=1),
                mock.patch.object(
                    torch.cuda,
                    "synchronize",
                    side_effect=lambda _: events.append(("sync", None)),
                ),
                mock.patch.object(io, "load_file", side_effect=cpu_fixture),
                mock.patch.object(
                    io,
                    "_retire_completed_file_cache",
                    side_effect=lambda path: events.append(("retire", Path(path).name)),
                ),
            ):
                loaded = io._load_sharded_state_dict(temporary)
            self.assertEqual(set(loaded), {"a.weight", "b"})
            self.assertEqual(
                [event[0] for event in events],
                ["load", "sync", "retire", "load", "sync", "retire"],
            )
            self.assertEqual(events[0][1], events[2][1])
            self.assertEqual(events[3][1], events[5][1])

    def test_low_host_rejects_no_gpu_offload_and_unqualified_architecture(self):
        with tempfile.TemporaryDirectory() as temporary:
            save_file({"a": torch.ones(1)}, str(Path(temporary) / "a.safetensors"))
            with (
                mock.patch.dict(os.environ, {"SMS_LOW_HOST_MEMORY": "1"}),
                mock.patch.object(torch.cuda, "is_available", return_value=False),
            ):
                with self.assertRaisesRegex(RuntimeError, "exactly one"):
                    io._load_sharded_state_dict(temporary)
        with mock.patch.dict(os.environ, {"SMS_LOW_HOST_MEMORY": "1"}):
            with self.assertRaisesRegex(ValueError, "offload"):
                _low_host_mode(SimpleNamespace(model_type="llama"), "cpu")
            with self.assertRaisesRegex(ValueError, "Llama"):
                _low_host_mode(SimpleNamespace(model_type="qwen3"), "cuda:0")
        with mock.patch.dict(os.environ, {"SMS_LOW_HOST_MEMORY": "0"}):
            self.assertFalse(
                _low_host_mode(SimpleNamespace(model_type="anything"), "cpu")
            )

    def test_scale_initialization_preserves_cpu_fp32_values(self):
        scale = torch.tensor([[0.5, 1, 2.5]], dtype=torch.float8_e4m3fn)
        scale2 = torch.tensor(0.00031, dtype=torch.float32)
        expected = (scale.float() * scale2.float()).contiguous()
        self.assert_tensor_bytes_equal(
            _initial_combined_scale(scale, scale2, True), expected
        )
        self.assert_tensor_bytes_equal(
            _initial_combined_scale(scale, scale2, False), expected
        )


if __name__ == "__main__":
    unittest.main()
