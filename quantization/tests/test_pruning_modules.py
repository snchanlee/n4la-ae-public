"""CPU numerical and packed-state contracts for the extracted pruning modules."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
sys.path.insert(0, str(RUNTIME))
from sms.pruning import (
    activation,
    assignment,
    hessian,
    packed_weights,
    refinement,
    structure,
)
from sms.utils import FP4C, FP4M, FP4V, M0F, qn_chunked
from sms.utils.nvfp4_trainable import NVFP4PackedLinear, _unpack_nibbles


class PruningModules(unittest.TestCase):
    def setUp(self):
        device = os.environ.get("N4LA_TEST_DEVICE", "cpu")
        if device.startswith("cuda"):
            self.assertTrue(
                torch.cuda.is_available(), "CUDA test was requested but unavailable"
            )
        self.device_context = torch.device(device)
        self.device_context.__enter__()
        self.addCleanup(lambda: self.device_context.__exit__(None, None, None))
        torch.manual_seed(123)
        self.fa, self.fm, self.fc, self.mf = [
            x.to(device) for x in (FP4V, FP4M, FP4C, M0F)
        ]

    def test_bfp_zero_padding_dtype_and_no_source_mutation(self):
        value = torch.tensor(
            [[0.0] * 17, [float(i - 8) / 8 for i in range(17)]], dtype=torch.bfloat16
        )
        original = value.clone()
        with mock.patch.dict(
            os.environ,
            {
                "SMS_PRUNER_ACT_BFP_SCALE": "e8m0",
                "SMS_PRUNER_ACT_BFP_PERCENTILE": "100",
                "SMS_PRUNER_ACT_BFP_SCALE_MULT": "1",
            },
        ):
            result = activation._bfp_quantize_for_hessian(value, bits=8, block_size=16)
        self.assertEqual(result.shape, value.shape)
        self.assertEqual(result.dtype, value.dtype)
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.equal(result[0], value[0]))
        self.assertTrue(torch.equal(value, original))
        self.assertIs(activation._bfp_quantize_for_hessian(value, bits=1), value)

    def test_mxint_matches_independent_shared_exponent_reference(self):
        value = torch.tensor([[0.0, 0.5, -0.75, 1.25, 0.125]], dtype=torch.float32)
        result = activation._mxint_quantize_for_hessian(value, bits=8, block_size=4)
        expected = torch.tensor([[0.0, 0.5, -0.75, 1.25, 0.125]])
        self.assertTrue(torch.equal(result, expected))
        self.assertIs(
            activation._maybe_quantize_refine_samples(None, act_quant="bfp"), None
        )

    def test_activation_hooks_only_selected_linear_and_are_removable(self):
        model = nn.Sequential(
            nn.Linear(16, 16, bias=False), nn.ReLU(), nn.Linear(16, 4, bias=False)
        )
        hooks = activation._register_hessian_activation_quant_hooks(
            model,
            ["0"],
            act_quant="mxint",
            bits=8,
            block_size=16,
            store_prequant_samples=True,
        )
        self.assertEqual(len(hooks), 1)
        value = torch.randn(2, 16)
        model(value)
        self.assertTrue(torch.equal(model[0]._sms_prequant_input, value))
        self.assertFalse(hasattr(model[2], "_sms_prequant_input"))
        for hook in hooks:
            hook.remove()
        self.assertFalse(model[0]._forward_pre_hooks)

    def test_hessian_objectives_match_explicit_quadratic_forms_with_tail(self):
        bs = 4
        raw = torch.randn(2, bs, bs)
        blocks = raw.transpose(-2, -1) @ raw + torch.eye(bs)
        diagonal = blocks.diagonal(dim1=-2, dim2=-1)[torch.tensor([0, 1, 0, 1, 0])]
        ctx = hessian._HessCtx(blocks, diagonal, 2, 4, 5, bs)
        error = torch.randn(5, bs)
        expected = torch.stack(
            [
                (
                    error[i] @ blocks[i % 2] @ error[i]
                    if i < 4
                    else (error[i].square() * diagonal[i]).sum()
                )
                for i in range(5)
            ]
        )[:, None]
        torch.testing.assert_close(ctx.block_hmse(error), expected)
        weight = torch.randn(5, bs)
        code = torch.randn(5, bs)
        numerator = []
        denominator = []
        for i in range(5):
            mat = blocks[i % 2] if i < 4 else torch.diag(diagonal[i])
            numerator.append(code[i] @ mat @ weight[i])
            denominator.append((code[i] @ mat @ code[i]).clamp(min=1e-12))
        torch.testing.assert_close(
            ctx.block_hls(weight, code),
            (torch.stack(numerator) / torch.stack(denominator))[:, None],
        )

    def test_row_and_block_refinement_recover_known_positive_scale(self):
        weight = torch.randn(3, 8)
        target = weight * 1.1
        samples = torch.eye(8)
        result, scale, stats = refinement._row_scale_refine(
            target, weight, samples, torch.ones(3, 2), clip=0.25
        )
        torch.testing.assert_close(result, target)
        torch.testing.assert_close(scale, torch.full((3, 2), 1.1))
        self.assertLess(stats["sse_after"], stats["sse_before"])
        result, scale, stats = refinement._block_scale_refine(
            target, weight, samples, torch.ones(3, 2), bs=4, passes=1, clip=0.25
        )
        torch.testing.assert_close(result, target)
        torch.testing.assert_close(scale, torch.full((3, 2), 1.1))
        self.assertLess(stats["sse_after"], stats["sse_before"])

    def test_packed_permutations_preserve_codes_and_row_metadata(self):
        codes = torch.randint(0, 16, (3, 32), dtype=torch.uint8)
        packed = packed_weights._pack_nibbles(codes)
        scale = torch.arange(1, 7, dtype=torch.float32).reshape(3, 2)
        bias = torch.arange(3, dtype=torch.float32)
        expected_scale = scale.clone()
        module = NVFP4PackedLinear(packed, init_block_scale=scale, bias=bias)
        permutation = torch.arange(32).reshape(2, 16).flip(1).reshape(-1)
        packed_weights._packed_permute_cols(module, permutation)
        self.assertTrue(
            torch.equal(_unpack_nibbles(module.packed_w), codes[:, permutation])
        )
        rows = torch.tensor([2, 0, 1])
        packed_weights._packed_permute_rows(module, rows)
        self.assertTrue(
            torch.equal(_unpack_nibbles(module.packed_w), codes[rows][:, permutation])
        )
        self.assertTrue(torch.equal(module.scale, expected_scale[rows]))
        self.assertTrue(torch.equal(module.bias, bias[rows]))

    def test_structural_search_respects_group_budget_and_hessian_immutability(self):
        fa, fm, fc, mf = self.fa, self.fm, self.fc, self.mf
        idx = torch.full((3, 4), 3, dtype=torch.long)
        target = torch.rand(3, 4) + 0.2
        sign = torch.ones_like(target)
        mag = target * 6
        m0, _ = qn_chunked(mag, fm)
        hp = torch.ones_like(target)
        structure._lane_diag_structural_refine(
            idx, m0, sign, target, hp, fa, fc, mf, 4, 1, chunk_rows=2
        )
        self.assertTrue(((fc[idx] == 2).sum(1) <= 1).all())
        idx = torch.full((3, 4), 3, dtype=torch.long)
        matrix = torch.eye(4)[None]
        original = matrix.clone()
        structure._lane_fullh_structural_refine(
            idx, m0, sign, mag, target, matrix, 1, fa, fm, fc, mf, 4, 1, chunk_rows=2
        )
        self.assertTrue(((fc[idx] == 2).sum(1) <= 1).all())
        self.assertTrue(torch.equal(matrix, original))

    def test_assignment_returns_finite_codebook_values(self):
        weight = torch.randn(3, 8)
        blocks, _, pad, count, groups, full, device = hessian._prepare_blocks(weight, 4)
        ctx, group_index = hessian._prepare_hessian(
            torch.ones(8), count, groups, full, 4, pad, device
        )
        ablation = dict(
            hoss=True,
            banned_codes=None,
            cost_mode="coupled",
            hwr=True,
            scale_co_opt=True,
        )
        scales = assignment._select_scales(blocks, ctx, ablation, self.fa)
        mask = assignment._compute_prune_mask(
            blocks, scales, ctx, group_index, 0.75, ablation, self.fa, self.fm, self.fc
        )
        idx, scales = assignment._iterative_assign(
            blocks, scales, mask, ctx, 2, ablation, self.fa, self.fm, self.mf
        )
        self.assertTrue(torch.isfinite(scales).all())
        self.assertTrue(((idx >= 0) & (idx < len(self.fa))).all())
        self.assertEqual(idx.shape, blocks.shape)


if __name__ == "__main__":
    unittest.main()
