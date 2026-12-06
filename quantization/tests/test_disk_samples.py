"""Exact sample-bank values, collection math and active-alias lifetimes."""

import gc
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from sms.utils.collectors import BlockHessianCollector
from sms.utils.disk_samples import DiskSampleBank


class DiskSamples(unittest.TestCase):
    def test_fp32_bits_order_and_rng_are_unchanged_after_release(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "private"
            value = torch.tensor([[0.0, -0.0, 1.25], [3.5, float("inf"), -2.25]])
            rng = torch.get_rng_state().clone()
            bank = DiskSampleBank(root)
            bank["layer"] = value
            self.assertEqual(bank.row_count("layer"), 2)
            mapped = bank["layer"]
            bank.release()
            self.assertTrue(
                torch.equal(mapped.view(torch.uint8), value.view(torch.uint8))
            )
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            del mapped
            bank.close()
            gc.collect()
            self.assertFalse(list(root.glob("samples-*/*.bin")))

    def test_replaced_and_closed_entry_preserves_detached_active_alias(self):
        with tempfile.TemporaryDirectory() as temporary:
            bank = DiskSampleBank(Path(temporary) / "private")
            original = torch.arange(24, dtype=torch.float32).reshape(3, 8)
            bank["layer"] = original
            view = bank["layer"]
            old_path = bank.entries["layer"].path
            alias = view.detach()[:, 2:]
            del view
            gc.collect()
            bank["layer"] = original + 50
            self.assertTrue(
                old_path.exists(), "Active Tensor aliases must retain their file"
            )
            bank.close()
            self.assertTrue(old_path.exists())
            self.assertTrue(torch.equal(alias, original[:, 2:]))
            del alias
            gc.collect()
            self.assertFalse(old_path.exists())

    def test_entry_adoption_survives_source_close_without_duplicate_storage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "private"
            source, target = DiskSampleBank(root), DiskSampleBank(root)
            expected = torch.arange(20, dtype=torch.float32).reshape(4, 5)
            source["layer"] = expected
            view = source["layer"]
            target["layer"] = view
            self.assertIs(source.entries["layer"], target.entries["layer"])
            self.assertEqual(len(list(root.glob("samples-*/*.bin"))), 1)
            source.close()
            del view
            gc.collect()
            self.assertTrue(torch.equal(target["layer"], expected))
            target.close()
            gc.collect()
            self.assertFalse(list(root.glob("samples-*/*.bin")))

    def test_collector_hessians_counts_and_samples_match_legacy_bitwise(self):
        torch.manual_seed(19)
        model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 8))
        batches = [torch.randn(3, 16), torch.randn(4, 16), torch.randn(2, 16)]

        def collect(env):
            with mock.patch.dict(os.environ, env):
                collector = BlockHessianCollector(
                    model, ["0", "1"], max_input_samples=5
                )
                for batch in batches:
                    model(batch)
                collector.remove()
                collector.finalize()
                return collector

        legacy = collect({"SMS_LOW_HOST_MEMORY": "0"})
        with tempfile.TemporaryDirectory() as temporary:
            spilled = collect(
                {
                    "SMS_LOW_HOST_MEMORY": "1",
                    "SMS_SAMPLE_BANK_DIR": str(Path(temporary) / "private"),
                }
            )
            self.assertIsInstance(spilled.samples, DiskSampleBank)
            self.assertEqual(spilled.counts, legacy.counts)
            for name in ["0", "1"]:
                self.assertTrue(
                    torch.equal(spilled.h_blocks[name], legacy.h_blocks[name])
                )
                self.assertTrue(torch.equal(spilled.get(name), legacy.get(name)))
                self.assertTrue(
                    torch.equal(spilled.get_samples(name), legacy.get_samples(name))
                )
            spilled.samples.close()

    def test_private_directory_and_exact_dtype_are_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            public = Path(temporary) / "public"
            public.mkdir(mode=0o755)
            with self.assertRaisesRegex(RuntimeError, "private owned"):
                DiskSampleBank(public)
            bank = DiskSampleBank(Path(temporary) / "private")
            with self.assertRaisesRegex(ValueError, "FP32"):
                bank["layer"] = torch.ones(3, 4, dtype=torch.bfloat16)
            bank.close()


if __name__ == "__main__":
    unittest.main()
