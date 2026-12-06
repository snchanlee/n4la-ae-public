"""Small CPU shard fixtures; these do not establish model accuracy."""

import contextlib
import copy
import io
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from safetensors.torch import load_file, save_file

from n4la_ae.bootstrap_conversion import convert_ct_to_native, export_fused_ct
from n4la_ae.bootstrap_reasoning import (
    _run_pruner,
    _stage,
    generate,
    validate_generated_contract,
)
from n4la_ae.cache_io import sha256_file
from n4la_ae.common import ROOT, read, write


class ReasoningGenerationTest(unittest.TestCase):
    def contract_fixture(self):
        recipe = read(ROOT / "recipes/reasoning_generation.json")
        metadata = copy.deepcopy(recipe["expected_metadata"])
        del metadata["swap_targets"]
        del metadata["act_refine_roles"]
        return metadata, recipe

    def test_missing_legacy_fields_have_separate_evidence_without_metadata_edits(self):
        metadata, recipe = self.contract_fixture()
        original = copy.deepcopy(metadata)
        receipt = validate_generated_contract(metadata, recipe)
        self.assertEqual(metadata, original)
        self.assertEqual(receipt["reported_metadata"], original)
        self.assertEqual(receipt["effective_contract"], recipe["expected_metadata"])
        self.assertEqual(
            set(receipt["inferred_fields"]), {"swap_targets", "act_refine_roles"}
        )
        for evidence in receipt["inferred_fields"].values():
            self.assertIn("runtime/sms/pruner.py", evidence["source_sha256"])
            self.assertIn("semantics", evidence)
        self.assertEqual(
            receipt["inferred_fields"]["act_refine_roles"]["argument"]["roles"],
            ["down", "gate", "q", "up"],
        )
        receipt["reported_metadata"]["structured"] = "changed"
        self.assertEqual(metadata, original)

    def test_present_metadata_mismatches_are_never_inferred(self):
        for key, value in (
            ("swap_targets", None),
            ("swap_targets", "all"),
            ("act_refine_roles", ["q"]),
            ("hoss_points", 99),
        ):
            with self.subTest(key=key, value=value):
                metadata, recipe = self.contract_fixture()
                metadata[key] = value
                with self.assertRaisesRegex(ValueError, "recipe mismatch: " + key):
                    validate_generated_contract(metadata, recipe)

    def test_role_argv_must_match_even_when_metadata_reports_expected_roles(self):
        for present in (False, True):
            metadata, recipe = self.contract_fixture()
            if present:
                metadata["act_refine_roles"] = recipe["expected_metadata"][
                    "act_refine_roles"
                ]
            for arguments in (
                ["--act_refine_roles", "q"],
                [],
                ["--act_refine_roles", "down,gate,q,up", "--act_refine_roles=q"],
                ["--act_refine_roles"],
            ):
                with self.subTest(present=present, arguments=arguments):
                    with self.assertRaises(ValueError):
                        validate_generated_contract(
                            metadata, recipe, pruner_args=arguments
                        )
        receipt = validate_generated_contract(
            metadata, recipe, pruner_args=["--act_refine_roles=up,q,gate,down"]
        )
        self.assertEqual(
            receipt["role_argument_evidence"]["roles"], ["down", "gate", "q", "up"]
        )

    def test_missing_metadata_rejects_changed_implementation(self):
        metadata, recipe = self.contract_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relative in ("runtime/sms/pruner.py", "runtime/sms/cli/pruning.py"):
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes((ROOT / relative).read_bytes())
            source = root / "runtime/sms/pruner.py"
            source.write_text(
                source.read_text().replace(
                    "can = is_m1_now[:, kp] & was_collapsed[:, cp]",
                    "can = is_m1_now[:, kp]",
                )
            )
            with self.assertRaisesRegex(ValueError, "Unreviewed legacy"):
                validate_generated_contract(metadata, recipe, runtime_root=root)

    def test_other_missing_metadata_and_unsupported_fixed_policy_rejected(self):
        metadata, recipe = self.contract_fixture()
        del metadata["hoss_points"]
        with self.assertRaisesRegex(ValueError, "missing metadata: hoss_points"):
            validate_generated_contract(metadata, recipe)
        metadata, recipe = self.contract_fixture()
        recipe["expected_metadata"]["swap_targets"] = "all"
        with self.assertRaisesRegex(ValueError, "Unsupported missing swap_targets"):
            validate_generated_contract(metadata, recipe)

    def test_fully_reported_metadata_does_not_require_legacy_source_allowlist(self):
        _, recipe = self.contract_fixture()
        metadata = copy.deepcopy(recipe["expected_metadata"])
        receipt = validate_generated_contract(metadata, recipe, runtime_root="/absent")
        self.assertEqual(receipt["inferred_fields"], {})

    def fixture(self, root):
        source = root / "source"
        source.mkdir()
        state = {}
        for role in (
            "q_proj",
            "k_proj",
            "v_proj",
            "gate_proj",
            "up_proj",
            "o_proj",
            "down_proj",
        ):
            base = (
                "model.layers.0."
                + (
                    "self_attn."
                    if role in {"q_proj", "k_proj", "v_proj", "o_proj"}
                    else "mlp."
                )
                + role
            )
            state[base + ".weight_packed"] = torch.tensor(
                [[0x21, 0x43, 0x65, 0x87, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8
            )
            state[base + ".weight_scale"] = torch.tensor(
                [[2.0]], dtype=torch.float8_e4m3fn
            )
            state[base + ".weight_global_scale"] = torch.tensor(4.0)
            state[base + ".input_global_scale"] = torch.tensor(13.0)
        state["lm_head.weight"] = torch.ones((2, 16), dtype=torch.bfloat16)
        save_file(state, str(source / "model.safetensors"))
        write(
            source / "config.json",
            {"model_type": "qwen2", "quantization_config": {"ignore": ["lm_head"]}},
        )
        return source, state

    def test_convert_and_original_fused_export_math_preserve_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, original = self.fixture(root)
            digest = sha256_file(source / "model.safetensors")
            native = root / "native"
            convert_ct_to_native(source, native, expected_weights=7)
            packed = load_file(str(native / "weights-00000.safetensors"))
            q = "model.layers.0.self_attn.q_proj"
            k = "model.layers.0.self_attn.k_proj"
            self.assertEqual(float(packed[q + ".weight_scale_2"]), 0.25)
            self.assertTrue(
                torch.equal(packed[q + ".weight"], original[q + ".weight_packed"])
            )
            # A generated pruner checkpoint has independent global scales.
            packed[q + ".weight_scale_2"] = torch.tensor(0.5)
            packed[k + ".weight_scale_2"] = torch.tensor(0.125)
            save_file(packed, str(native / "weights-00000.safetensors"))
            meta = read(native / "metadata.json")
            meta.update(stage="pruning", structured="1:4")
            write(native / "metadata.json", meta)
            output = root / "fused"
            report = export_fused_ct(
                source, native, output, expected_weights=7, expected_groups=2
            )
            exported = load_file(str(output / "model.safetensors"))
            self.assertEqual(report["replaced_tensor_count"], 21)
            self.assertEqual(float(exported[q + ".weight_global_scale"]), 2.0)
            self.assertEqual(float(exported[k + ".weight_global_scale"]), 2.0)
            self.assertEqual(float(exported[k + ".weight_scale"].float()), 0.5)
            self.assertTrue(
                torch.equal(
                    exported[q + ".weight_packed"], original[q + ".weight_packed"]
                )
            )
            self.assertEqual(float(exported[q + ".input_global_scale"]), 13.0)
            self.assertTrue(
                torch.equal(exported["lm_head.weight"], original["lm_head.weight"])
            )
            self.assertEqual(digest, sha256_file(source / "model.safetensors"))
            self.assertEqual(read(source / "config.json"), read(output / "config.json"))

    def test_export_rejects_unpruned_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _ = self.fixture(root)
            native = root / "native"
            convert_ct_to_native(source, native)
            with self.assertRaisesRegex(ValueError, "our completed"):
                export_fused_ct(
                    source,
                    native,
                    root / "output",
                    expected_weights=7,
                    expected_groups=2,
                )

    def test_bad_divisor_rejected(self):
        from n4la_ae.bootstrap_conversion import ct_to_native_state

        for value in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ct_to_native_state({"a.weight_global_scale": torch.tensor(value)})

    def test_stage_resume_hashes_and_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "stage"

            def action(out):
                out.mkdir()
                (out / "weights").write_text("real output")

            _stage(output, "identity", action, memo=None)
            with patch("builtins.print"):
                _stage(
                    output, "identity", lambda _: self.fail("must resume"), memo=None
                )
            with self.assertRaisesRegex(ValueError, "identity"):
                _stage(output, "different", action, memo=None)
            (output / "weights").write_text("changed")
            with self.assertRaisesRegex(ValueError, "bytes changed"):
                _stage(output, "identity", action, memo=None)
            output2 = root / "failed"

            def fail(out):
                out.mkdir()
                raise RuntimeError("pruner failed")

            with self.assertRaises(RuntimeError):
                _stage(output2, "identity", fail, memo=None)
            self.assertFalse(output2.exists())
            self.assertFalse(output2.with_name("failed.complete.json").exists())

    def test_generation_calls_our_pruner_and_resumes_verified_artifacts(self):
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _ = self.fixture(root)
            calibration = root / "calibration.jsonl"
            calibration.write_text('{"text":"frozen calibration"}\n')
            spec = dict(
                schema_version=1,
                models=["reasoning32b"],
                profile="quick",
                work_dir=str(root / "work"),
                hf_home=str(root / "hf"),
            )
            assets = dict(
                suite_config={"N4LA_CALIBRATION_JSONL": str(calibration)},
                reasoning_configs={
                    "math": {"N4LA_REASONING_NVFP4": str(source)},
                    "lighteval": {"N4LA_REASONING_NVFP4": str(source)},
                },
            )
            recipe = dict(
                schema_version=1,
                structured="1:4",
                calibration_source="pg19_fineweb",
                pruner_args=[],
            )
            original_read = read

            def recipe_read(path):
                return (
                    recipe
                    if Path(path).name == "reasoning_generation.json"
                    else original_read(path)
                )

            def generated(model, native, calib, output, recipe, attempt):
                output.mkdir()
                checkpoint = output / "max4_pruned_nvidia_nvfp4_s1of4f"
                shutil.copytree(native, checkpoint)
                meta = read(checkpoint / "metadata.json")
                meta.update(stage="pruning", structured="1:4")
                write(checkpoint / "metadata.json", meta)
                write(
                    output / "generated_checkpoint.json",
                    dict(relative_path=checkpoint.name),
                )

            with (
                patch("n4la_ae.bootstrap_assets.disk_budget"),
                patch("n4la_ae.bootstrap_reasoning.read", side_effect=recipe_read),
                patch(
                    "n4la_ae.bootstrap_reasoning.convert_ct_to_native",
                    side_effect=lambda s, o, **kw: convert_ct_to_native(
                        s, o, expected_weights=7
                    ),
                ),
                patch(
                    "n4la_ae.bootstrap_reasoning.export_fused_ct",
                    side_effect=lambda s, p, o: export_fused_ct(
                        s, p, o, expected_weights=7, expected_groups=2
                    ),
                ),
                patch(
                    "n4la_ae.bootstrap_reasoning._run_pruner", side_effect=generated
                ) as run,
            ):
                result = generate(spec, assets)
                run.assert_called_once()
                self.assertTrue(
                    Path(
                        result["reasoning_configs"]["math"]["N4LA_REASONING_SPR_1_4"]
                    ).is_dir()
                )
                self.assertEqual(
                    result["reasoning_configs"]["math"]["N4LA_REASONING_SPR_1_4"],
                    result["reasoning_configs"]["lighteval"]["N4LA_REASONING_SPR_1_4"],
                )
                self.assertFalse(
                    result["reasoning_generation"]["accuracy_evaluation_completed"]
                )
                self.assertNotIn(
                    "N4LA_REASONING_SPR_1_4", assets["reasoning_configs"]["math"]
                )
                generate(spec, assets)
                run.assert_called_once()

    def test_pruner_progress_is_visible_and_private_log_is_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "result"
            output.mkdir()
            child = MagicMock(stdout=io.StringIO("pruning step 1\npruning step 2\n"))
            child.wait.return_value = 0
            visible = io.StringIO()
            with (
                patch(
                    "n4la_ae.bootstrap_reasoning.subprocess.Popen", return_value=child
                ),
                contextlib.redirect_stdout(visible),
            ):
                _run_pruner("model", "native", "calibration", output, {}, root)
            self.assertIn("pruning step 1", visible.getvalue())
            self.assertEqual(
                (output / "prune.log").read_text(), "pruning step 1\npruning step 2\n"
            )
            self.assertEqual(stat.S_IMODE((output / "prune.log").stat().st_mode), 0o600)
            self.assertTrue((output / "prune_request.json").exists())

    def test_failed_pruner_preserves_diagnostic_log_and_propagates_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child = MagicMock(stdout=io.StringIO("failed layer\n"))
            child.wait.return_value = 7
            with (
                patch(
                    "n4la_ae.bootstrap_reasoning.subprocess.Popen", return_value=child
                ),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(subprocess.CalledProcessError) as error,
            ):
                _run_pruner("model", "native", "calibration", root / "result", {}, root)
            self.assertEqual(error.exception.returncode, 7)
            self.assertEqual((root / "prune.log").read_text(), "failed layer\n")
            self.assertTrue((root / "prune_request.json").is_file())

    def test_no_reasoning_is_noop_and_does_not_import_pruner(self):
        assets = {"reasoning_configs": {"math": {"a": 1}}}
        with patch("n4la_ae.bootstrap_reasoning._run_pruner") as run:
            self.assertEqual(
                generate({"schema_version": 1, "models": ["nano9b"]}, assets), assets
            )
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
