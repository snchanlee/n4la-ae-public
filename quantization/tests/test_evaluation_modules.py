"""Portable tensor/hook contracts for the separated evaluation helpers.

Set N4LA_TEST_DEVICE=cuda for a bounded CUDA check. No model download or full
model load is performed; only small synthetic tensors and toy modules are used.
"""

import contextlib
import io
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
from sms import evaluator  # noqa: E402
from sms.evaluation import (
    activation,
    devices,
    formats,
    hooks,
    metadata,
    smoothing,
    tasks,
)  # noqa: E402

DEVICE = os.environ.get("N4LA_TEST_DEVICE", "cpu")


class TinyCalibrationModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(32, 4)
        self.proj = torch.nn.Linear(4, 3, bias=False)
        with torch.no_grad():
            self.embed.weight.copy_(torch.arange(128).reshape(32, 4) / 64 - 1)
            self.proj.weight.copy_(torch.arange(12).reshape(3, 4) / 16 + 0.125)
        self.to(DEVICE)

    def forward(self, input_ids):
        return self.proj(self.embed(input_ids))


class TinyTokenizer:
    def __call__(self, *args, **kwargs):
        return SimpleNamespace(input_ids=torch.arange(32).reshape(1, 32))


class EvaluationModules(unittest.TestCase):
    def tensor(self, values, **kwargs):
        return torch.tensor(values, device=DEVICE, **kwargs)

    def test_compatibility_exports_and_orchestration_monkeypatch_scope(self):
        exports = {
            "_bfp_quantize": formats,
            "_ActivationQuantHook": hooks,
            "apply_activation_smoothquant": smoothing,
            "build_act_quant_hook": activation,
            "_model_output_device": devices,
            "query_checkpoint_metadata": metadata,
            "resolve_acc_tasks": tasks,
        }
        for name, module in exports.items():
            self.assertIs(getattr(evaluator, name), getattr(module, name))
        # The runner patches this symbol before invoking the unchanged orchestration.
        self.assertIs(evaluator.evaluate_checkpoint.__globals__, vars(evaluator))
        self.assertIs(
            evaluator.evaluate_checkpoint.__globals__["load_calib_and_eval_texts"],
            evaluator.load_calib_and_eval_texts,
        )

    def test_known_representable_format_values(self):
        fp4 = self.tensor(
            [-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6, 0]
        )
        torch.testing.assert_close(formats._nvfp4_quantize(fp4), fp4, rtol=0, atol=0)
        torch.testing.assert_close(
            formats._fp4_pertensor_quantize(fp4), fp4, rtol=0, atol=0
        )
        integer = self.tensor([-3.0, -1.0, 1.0, 3.0])
        torch.testing.assert_close(
            formats._bfp_quantize(integer, bits=3, block_size=4),
            integer,
            rtol=0,
            atol=0,
        )
        exact = self.tensor([3.0, 2.0, 1.0, 0.0])
        torch.testing.assert_close(
            formats._mxint_quantize(exact, bits=4, block_size=4), exact, rtol=0, atol=0
        )

    def test_quantizers_preserve_padded_shapes_dtype_and_empty_inputs(self):
        modes = (
            "float32",
            "e8m0",
            "e12m0",
            "e8m4",
            "e8m4_mse",
            "e6m2",
            "e6m2_nearest",
            "e5m2_mse",
        )
        source = torch.linspace(-3.1, 4.2, 33, device=DEVICE).reshape(3, 11).t()
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            values = source.to(dtype)
            for mode in modes:
                with self.subTest(dtype=dtype, mode=mode):
                    quant = activation._act_quant_fn("bfp", 8, 16, act_bfp_scale=mode)
                    actual = quant(values)
                    self.assertEqual(actual.shape, values.shape)
                    self.assertEqual(actual.dtype, values.dtype)
                    self.assertTrue(bool(torch.isfinite(actual).all()))
                    empty = values[:0]
                    self.assertEqual(quant(empty).shape, empty.shape)

    def test_hook_lifetime_and_known_linear_input_quantization(self):
        model = torch.nn.Linear(16, 3, bias=False, device=DEVICE)
        with torch.no_grad():
            model.weight.copy_(torch.arange(48, device=DEVICE).reshape(3, 16) / 64)
        values = torch.linspace(-3, 4, 32, device=DEVICE).reshape(2, 16)
        baseline = model(values)
        expected = torch.nn.functional.linear(
            formats._nvfp4_quantize(values), model.weight
        )
        with activation.build_act_quant_hook(model, act_quant="nvfp4"):
            torch.testing.assert_close(model(values), expected, rtol=0, atol=0)
            self.assertEqual(len(model._forward_pre_hooks), 1)
        self.assertEqual(len(model._forward_pre_hooks), 0)
        torch.testing.assert_close(model(values), baseline, rtol=0, atol=0)

    def test_outlier_selection_counts_and_compensated_hook_restore(self):
        values = self.tensor([[1.0, -8.0, 2.0, 3.0, -9.0, 4.0]])
        mask = hooks._build_dynamic_outlier_mask(values, per_block=1, block_size=4)
        torch.testing.assert_close(
            mask, self.tensor([[False, True, False, False, True, False]])
        )
        model = torch.nn.Linear(6, 2, bias=False, device=DEVICE)
        baseline = model(values)
        with hooks._ActivationCompensatedQuantHook(
            model,
            {"": self.tensor([2.0] * 6)},
            lambda x: torch.zeros_like(x),
            dynamic_outlier_per_block=1,
            dynamic_outlier_block_size=4,
        ):
            expected = torch.nn.functional.linear(
                torch.where(mask, values, 0), model.weight
            )
            torch.testing.assert_close(model(values), expected, rtol=0, atol=0)
        torch.testing.assert_close(model(values), baseline, rtol=0, atol=0)

    def test_smoothquant_weight_transform_preserves_tiny_model_output(self):
        model = TinyCalibrationModel()
        tokens = torch.arange(32, device=DEVICE).reshape(1, 32)
        baseline = model(tokens)
        with contextlib.redirect_stdout(io.StringIO()):
            hook, stats = smoothing.apply_activation_smoothquant(
                model,
                TinyTokenizer(),
                ["local synthetic calibration"],
                alpha=0.5,
                min_scale=0.25,
                max_scale=4,
                max_chunks=1,
                ctx_size=1,
                power2=True,
            )
        try:
            self.assertEqual(stats["num_smoothed"], 1)
            torch.testing.assert_close(model(tokens), baseline, rtol=0, atol=0)
        finally:
            hook.remove()
        self.assertEqual(len(model.proj._forward_pre_hooks), 0)
        self.assertEqual(len(model.proj._forward_hooks), 0)

    def test_task_and_metadata_contracts(self):
        self.assertEqual(
            tasks.resolve_acc_tasks(acc_tasks="boolq, piqa, boolq"), ["boolq", "piqa"]
        )
        with self.assertRaises(ValueError):
            tasks.resolve_acc_tasks(acc_suite="missing")
        self.assertEqual(metadata._metadata_lookup({"a": {"b": 2}}, "a.b"), 2)
        with self.assertRaises(KeyError):
            metadata._metadata_lookup({"a": 1}, "a.b")


if __name__ == "__main__":
    unittest.main()
