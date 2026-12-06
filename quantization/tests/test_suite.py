"""CPU-only matrix/configuration/supervision contracts; subprocesses are simulated."""

import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from n4la_ae import suite  # noqa: E402
from n4la_ae.suite_config import Settings, read_config, save_config  # noqa: E402


class TTY(io.StringIO):
    def isatty(self):
        return True


class EvaluationSuite(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = {
            "N4LA_OUTPUT_DIR": str(self.root / "outputs"),
            "N4LA_TEXTS_DIR": str(self.root / "texts"),
            "N4LA_CALIBRATION_JSONL": str(self.root / "calib.jsonl"),
            "N4LA_NANO_MIXED_CALIBRATION_JSONL": str(self.root / "mixed.jsonl"),
            "CUDA_VISIBLE_DEVICES": "GPU-test-device",
        }
        texts = self.root / "texts"
        texts.mkdir()
        (texts / "wikitext2_raw_test.json").write_text(json.dumps(["wiki text"]))
        (texts / "c4_validation_first_2048.json").write_text(json.dumps(["c4"] * 2048))
        for file in ("calib.jsonl", "mixed.jsonl"):
            (self.root / file).write_text('{"text":"local calibration"}\n')
        for prefix in ("QWEN", "NANO"):
            model = self.root / (prefix + " model $(touch SHOULD_NOT_EXIST)")
            model.mkdir()
            (model / "config.json").write_text("{}")
            dense = self.root / (prefix + "-dense")
            dense.mkdir()
            (dense / "config.json").write_text('{"torch_dtype":"bfloat16"}')
            (dense / "model.safetensors").write_bytes(b"dense-placeholder")
            self.env[f"N4LA_{prefix}_MODEL_DIR"] = str(model)
            self.env[f"N4LA_{prefix}_DENSE_MODEL_DIR"] = str(dense)
            packed = self.root / (prefix + "-nvfp4")
            self.make_packed(packed)
            self.env[f"N4LA_{prefix}_NVFP4"] = str(packed)
            for ratio in suite.RATIOS:
                checkpoint = self.root / (prefix + "-spr-" + ratio.replace(":", "_"))
                self.make_packed(checkpoint, ratio)
                self.env[f"N4LA_{prefix}_SPR_{ratio.replace(':', '_')}"] = str(
                    checkpoint
                )
            for method in ("M2XFP", "MSQA8"):
                cache = self.root / (prefix + "-" + method + ".pt")
                cache.write_bytes(b"cache-placeholder")
                self.env[f"N4LA_{prefix}_{method}_CACHE"] = str(cache)

    def make_packed(self, path, ratio=None):
        path.mkdir()
        metadata = {"storage": "nvfp4_packed", "quant_method": "nvidia_nvfp4"}
        if ratio:
            metadata.update(stage="pruning", structured=ratio)
        (path / "metadata.json").write_text(json.dumps(metadata))
        header = json.dumps(
            {
                "layer.weight": {
                    "dtype": "U8",
                    "shape": [1, 8],
                    "data_offsets": [0, 8],
                },
                "layer.weight_scale": {
                    "dtype": "F8_E4M3",
                    "shape": [1, 1],
                    "data_offsets": [8, 9],
                },
                "layer.weight_scale_2": {
                    "dtype": "F32",
                    "shape": [1],
                    "data_offsets": [9, 13],
                },
            }
        ).encode()
        (path / "model.safetensors").write_bytes(
            struct.pack("<Q", len(header)) + header + b"\0" * 13
        )

    def settings(self, **overrides):
        env = dict(self.env)
        env.update(overrides)
        return Settings(environ=env, interactive=False)

    def fake_runner(self, plan, *, fail=False):
        jobs = {job["plan"]["output"]: job for job in plan["jobs"]}
        calls = []

        def run(argv, **kwargs):
            calls.append((argv, kwargs))
            if fail:
                raise RuntimeError("simulated interrupted execution")
            output = argv[argv.index("--output") + 1]
            job = jobs[output]
            out = Path(output)
            out.mkdir(parents=True, exist_ok=True)
            identity = job["model"] + job["case_id"]
            (out / "plan.json").write_text(
                json.dumps(dict(identity=identity, plan=job["plan"]))
            )
            limited = (
                job["plan"]["ppl_windows"] is not None
                or not job["plan"]["accuracy"]
                or job["plan"]["acc_limit"] is not None
            )
            (out / "completion.json").write_text(
                json.dumps(
                    dict(status="complete", identity=identity, limited_check=limited)
                )
            )
            metrics = dict(
                ppl=8.0,
                ppl_c4=12.0,
                wiki_ppl=8.0,
                c4_ppl=12.0,
                acc={task: 70.0 for task in suite.COUNTS},
                avg_acc=70.0,
            )
            if job["method"] in {"nvfp4", "spr"}:
                (out / "metrics.json").write_text(json.dumps(dict(evaluation=metrics)))
            else:
                (out / "baseline").mkdir(exist_ok=True)
                (out / "baseline/combined.json").write_text(
                    json.dumps(dict(rows=[dict(evaluation=metrics)]))
                )

        return run, calls

    def test_default_quick_and_full_grids_and_scope(self):
        quick = suite.build_suite("quick", self.settings())
        full = suite.build_suite(
            "full", self.settings(N4LA_QUICK_ACC_LIMIT="1", N4LA_QUICK_PPL_WINDOWS="2")
        )
        self.assertEqual(len(quick["jobs"]), 4)
        self.assertEqual(len(full["jobs"]), 14)
        self.assertFalse(quick["paper_grid_complete"])
        self.assertTrue(full["paper_grid_complete"])
        self.assertTrue(
            all(
                j["plan"]["ppl_windows"] == 1 and not j["plan"]["accuracy"]
                for j in quick["jobs"]
            )
        )
        for job in full["jobs"]:
            self.assertIsNone(job["plan"]["ppl_windows"])
            self.assertIsNone(job["plan"]["acc_limit"])
            self.assertTrue(job["plan"]["accuracy"])
            self.assertNotIn("--skip-accuracy", job["argv"])
            self.assertNotIn("--ppl-windows", job["argv"])
        self.assertNotEqual(quick["output"], full["output"])

    def test_missing_last_case_is_rejected_before_any_execution(self):
        settings = self.settings()
        settings.values.pop("N4LA_NANO_SPR_1_16")
        with mock.patch.object(suite.subprocess, "run") as process:
            with self.assertRaisesRegex(ValueError, "N4LA_NANO_SPR_1_16"):
                suite.build_suite("full", settings)
            process.assert_not_called()
        self.assertFalse((self.root / "outputs").exists())

    def test_baselines_require_dense_source_even_with_cache(self):
        settings = self.settings(N4LA_METHODS="m2xfp", N4LA_MODELS="qwen3-8b")
        settings.values.pop("N4LA_QWEN_DENSE_MODEL_DIR")
        with self.assertRaisesRegex(ValueError, "DENSE_MODEL_DIR"):
            suite.build_suite("quick", settings)
        dense = Path(self.env["N4LA_QWEN_DENSE_MODEL_DIR"])
        (dense / "config.json").write_text(
            '{"quantization_config":{"quant_method":"modelopt"}}'
        )
        with self.assertRaisesRegex(ValueError, "original dense"):
            suite.build_suite("quick", self.settings(N4LA_METHODS="m2xfp"))

    def test_generate_uses_original_sources_and_distinct_nano_calibration(self):
        full = suite.build_suite("full", self.settings(), generate=True)
        for job in full["jobs"]:
            plan = job["plan"]
            self.assertEqual(
                plan["phase"], "evaluate" if job["method"] == "nvfp4" else "all"
            )
            if job["method"] in {"m2xfp", "msq-a8"}:
                self.assertTrue(plan["model_dir"].endswith("-dense"))
                self.assertIsNone(plan["checkpoint"])
            if job["method"] == "spr":
                self.assertTrue(plan["checkpoint"].endswith("-nvfp4"))
                expected = (
                    "mixed.jsonl"
                    if job["model"] == "nano9b" and job["ratio"] == "1:8"
                    else "calib.jsonl"
                )
                self.assertTrue(plan["calibration"].endswith(expected))
        self.assertNotEqual(
            full["output"], suite.build_suite("full", self.settings())["output"]
        )

    def test_explicit_config_environment_precedence_and_no_shell_evaluation(self):
        settings = Settings(
            {"N4LA_OUTPUT_DIR": "config-output"}, environ=self.env, interactive=False
        )
        self.assertEqual(settings.path("N4LA_OUTPUT_DIR"), self.root / "outputs")
        plan = suite.build_suite("quick", settings)
        self.assertIn(
            "$(touch SHOULD_NOT_EXIST)",
            plan["jobs"][0]["argv"][plan["jobs"][0]["argv"].index("--model-dir") + 1],
        )
        fake, calls = self.fake_runner(plan)
        suite.execute_suite(plan, settings, run=fake)
        self.assertEqual(len(calls), 4)
        self.assertTrue(all("shell" not in options for _, options in calls))
        self.assertFalse((self.root / "SHOULD_NOT_EXIST").exists())

    def test_prompt_is_cached_but_quick_defaults_are_not_saved(self):
        env = dict(self.env)
        value = env.pop("N4LA_QWEN_MODEL_DIR")
        stream = TTY(value + "\n")
        settings = Settings(environ=env, interactive=True, input_stream=stream)
        with contextlib.redirect_stderr(io.StringIO()) as messages:
            suite.build_suite("quick", settings)
        self.assertEqual(messages.getvalue().count("N4LA_QWEN_MODEL_DIR:"), 1)
        config = self.root / "config.json"
        save_config(config, settings)
        saved = read_config(config)
        self.assertNotIn("N4LA_METHODS", saved)
        self.assertNotIn("N4LA_RATIOS", saved)
        full = suite.build_suite(
            "full", Settings(saved, environ=self.env, interactive=False)
        )
        self.assertEqual(len(full["jobs"]), 14)
        self.assertEqual(config.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            save_config(config, settings)

    def test_config_rejects_unknown_secrets_and_non_scalar_values(self):
        file = self.root / "bad.json"
        for payload in [
            {"HF_TOKEN": "do-not-save"},
            {"N4LA_TEXTS_DIR": ["not", "scalar"]},
        ]:
            file.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                read_config(file)

    def test_actual_execution_requires_one_explicit_device(self):
        for value in ("", "0,1", "-1", "0; echo bad"):
            settings = self.settings(CUDA_VISIBLE_DEVICES=value)
            with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
                suite.cuda_device(settings)
        self.assertEqual(
            suite.cuda_device(self.settings(CUDA_VISIBLE_DEVICES="MIG-GPU-a/1/0")),
            "MIG-GPU-a/1/0",
        )

    def test_complete_scope_summary_and_no_paper_delta_for_quick(self):
        settings = self.settings()
        quick = suite.build_suite("quick", settings)
        fake, _ = self.fake_runner(quick)
        state = suite.execute_suite(quick, settings, run=fake)
        self.assertEqual(state["status"], "quick_limited_complete")
        rows = json.loads((Path(quick["output"]) / "summary.json").read_text())["rows"]
        self.assertEqual(len(rows), 4)
        self.assertTrue(all("accuracy_delta_pp" not in row for row in rows))
        full = suite.build_suite("full", self.settings())
        fake, _ = self.fake_runner(full)
        state = suite.execute_suite(full, self.settings(), run=fake)
        self.assertEqual(state["status"], "full_paper_matrix_complete")
        rows = json.loads((Path(full["output"]) / "summary.json").read_text())["rows"]
        self.assertEqual(len(rows), 14)
        self.assertTrue(all("accuracy_delta_pp" in row for row in rows))

    def test_subset_is_not_labeled_complete_paper_matrix(self):
        settings = self.settings(N4LA_MODELS="qwen3-8b", N4LA_METHODS="nvfp4")
        selected = suite.build_suite("full", settings)
        self.assertFalse(selected["paper_grid_complete"])
        fake, _ = self.fake_runner(selected)
        state = suite.execute_suite(selected, settings, run=fake)
        self.assertEqual(state["status"], "full_selected_matrix_complete")

    def test_failed_resume_invalidates_old_completion_and_retains_partial_status(self):
        settings = self.settings()
        selected = suite.build_suite("quick", settings)
        fake, _ = self.fake_runner(selected)
        suite.execute_suite(selected, settings, run=fake)
        out = Path(selected["output"])
        self.assertTrue((out / "suite_complete.json").is_file())
        fail, calls = self.fake_runner(selected, fail=True)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            suite.execute_suite(selected, settings, resume=True, run=fail)
        self.assertIn("--resume", calls[0][0])
        self.assertFalse((out / "suite_complete.json").exists())
        self.assertEqual(
            json.loads((out / "summary.json").read_text())["status"], "failed"
        )

    def test_resume_rejects_changed_plan_before_subprocess(self):
        settings = self.settings()
        selected = suite.build_suite("quick", settings)
        fake, _ = self.fake_runner(selected)
        suite.execute_suite(selected, settings, run=fake)
        changed = suite.build_suite("quick", self.settings(N4LA_BATCH_SIZE="2"))
        with mock.patch.object(suite.subprocess, "run") as process:
            with self.assertRaisesRegex(ValueError, "Suite plan changed"):
                suite.execute_suite(changed, self.settings(), resume=True, run=process)
            process.assert_not_called()

    def test_completion_scope_or_source_mismatch_cannot_be_reported_as_full(self):
        settings = self.settings(N4LA_MODELS="qwen3-8b", N4LA_METHODS="nvfp4")
        selected = suite.build_suite("full", settings)
        fake, _ = self.fake_runner(selected)
        fake(selected["jobs"][0]["argv"])
        job = selected["jobs"][0]
        out = Path(job["plan"]["output"])
        marker = json.loads((out / "completion.json").read_text())
        marker["limited_check"] = True
        (out / "completion.json").write_text(json.dumps(marker))
        with self.assertRaisesRegex(ValueError, "scope differs"):
            suite.collected_result(job, "full", {})
        marker["limited_check"] = False
        (out / "completion.json").write_text(json.dumps(marker))
        record = json.loads((out / "plan.json").read_text())
        record["plan"]["code_fingerprint"] = "changed"
        (out / "plan.json").write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "source/options changed"):
            suite.collected_result(job, "full", {})

    def test_source_drift_after_preflight_is_rejected_before_subprocess(self):
        settings = self.settings()
        selected = suite.build_suite("quick", settings)
        with (
            mock.patch.object(suite, "code_fingerprint", return_value="changed"),
            mock.patch.object(suite.subprocess, "run") as process,
        ):
            with self.assertRaisesRegex(ValueError, "Source changed after"):
                suite.execute_suite(selected, settings, run=process)
            process.assert_not_called()

    def test_suite_summary_and_cross_case_outputs_cannot_contain_inputs(self):
        suite_root = Path(self.env["N4LA_OUTPUT_DIR"]) / "full/checkpoints"
        for relative in ("summary.json", "jobs/nano9b/nvfp4/input-cache.pt"):
            with self.subTest(relative=relative):
                cache = suite_root / relative
                cache.parent.mkdir(parents=True, exist_ok=True)
                original = b"protected-cache-content"
                cache.write_bytes(original)
                settings = self.settings(
                    N4LA_METHODS="m2xfp,nvfp4", N4LA_QWEN_M2XFP_CACHE=str(cache)
                )
                with mock.patch.object(suite.subprocess, "run") as process:
                    with self.assertRaisesRegex(ValueError, "Suite output overlaps"):
                        suite.build_suite("full", settings)
                    process.assert_not_called()
                self.assertEqual(cache.read_bytes(), original)
                self.assertFalse((suite_root / "suite_plan.json").exists())
                cache.unlink()

    def test_execute_rechecks_global_inputs_before_bookkeeping_writes(self):
        selected = suite.build_suite("full", self.settings(N4LA_METHODS="m2xfp"))
        out = Path(selected["output"])
        cache = out / "summary.json"
        out.mkdir(parents=True)
        cache.write_bytes(b"protected-existing-cache")
        selected["jobs"][0]["plan"]["checkpoint"] = str(cache)
        with mock.patch.object(suite.subprocess, "run") as process:
            with self.assertRaisesRegex(ValueError, "Suite output overlaps"):
                suite.execute_suite(selected, self.settings(), resume=True, run=process)
            process.assert_not_called()
        self.assertEqual(cache.read_bytes(), b"protected-existing-cache")
        self.assertFalse((out / ".suite.lock").exists())

    def test_saved_config_cannot_write_into_any_input_directory(self):
        settings = self.settings()
        selected = suite.build_suite("quick", settings)
        for target in [
            Path(self.env["N4LA_QWEN_MODEL_DIR"]) / "saved-config.json",
            Path(self.env["N4LA_NANO_SPR_1_4"]) / "saved-config.json",
            Path(self.env["N4LA_TEXTS_DIR"]) / "saved-config.json",
            Path(self.env["N4LA_QWEN_NVFP4"]) / "saved-config.json",
            Path(self.env["N4LA_CALIBRATION_JSONL"]),
        ]:
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    # The calibration file is protected only by a generation
                    # suite, because an evaluation suite does not read it.
                    applicable = (
                        suite.build_suite("quick", self.settings(), generate=True)
                        if target.suffix == ".jsonl"
                        else selected
                    )
                    suite.validate_save_config(target, applicable)
        target = Path(self.env["N4LA_TEXTS_DIR"]) / "from-cli.json"
        with (
            mock.patch.dict(os.environ, self.env, clear=True),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            result = suite.main(
                [
                    "quick",
                    "--dry-run",
                    "--non-interactive",
                    "--save-config",
                    str(target),
                ]
            )
        self.assertEqual(result, 1)
        self.assertFalse(target.exists())
        self.assertEqual(
            suite.validate_save_config(self.root / "config-private.json", selected),
            self.root / "config-private.json",
        )

    def test_bookkeeping_and_saved_config_symlinks_are_rejected(self):
        suite_root = Path(self.env["N4LA_OUTPUT_DIR"]) / "full/checkpoints"
        suite_root.mkdir(parents=True)
        cache = Path(self.env["N4LA_QWEN_M2XFP_CACHE"])
        original = cache.read_bytes()
        for name in ("summary.csv", "summary.json.tmp", ".suite.lock"):
            with self.subTest(name=name):
                alias = suite_root / name
                alias.symlink_to(cache)
                with self.assertRaisesRegex(
                    ValueError, "bookkeeping must not be a symlink"
                ):
                    suite.build_suite("full", self.settings())
                self.assertEqual(cache.read_bytes(), original)
                alias.unlink()
        selected = suite.build_suite("quick", self.settings())
        config_alias = self.root / "config-alias.json"
        nonexistent_target = self.root / "new-config.json"
        config_alias.symlink_to(nonexistent_target)
        with self.assertRaisesRegex(ValueError, "must not be a symlink"):
            suite.validate_save_config(config_alias, selected)
        self.assertFalse(nonexistent_target.exists())

    def test_full_matrix_rejects_relabeling_one_spr_checkpoint(self):
        settings = self.settings(N4LA_QWEN_SPR_1_16=self.env["N4LA_QWEN_SPR_1_4"])
        with self.assertRaisesRegex(ValueError, "structured=1:16"):
            suite.build_suite("full", settings)
        metadata = Path(self.env["N4LA_NANO_SPR_1_4"]) / "metadata.json"
        metadata.unlink()
        with self.assertRaisesRegex(ValueError, "requires its own metadata.json"):
            suite.build_suite("quick", self.settings())

    def test_nvfp4_baseline_and_generation_source_cannot_be_pruned(self):
        pruned = self.env["N4LA_QWEN_SPR_1_4"]
        for generate, methods in [(False, "nvfp4"), (True, "spr")]:
            with self.subTest(generate=generate):
                with self.assertRaisesRegex(ValueError, "must not be a pruned"):
                    suite.build_suite(
                        "quick",
                        self.settings(N4LA_METHODS=methods, N4LA_QWEN_NVFP4=pruned),
                        generate=generate,
                    )
        metadata = Path(self.env["N4LA_QWEN_NVFP4"]) / "metadata.json"
        metadata.write_text(json.dumps(dict(stage="quantization", structured="1:4")))
        with self.assertRaisesRegex(ValueError, "must not be a pruned"):
            suite.build_suite("quick", self.settings(N4LA_METHODS="nvfp4"))
        metadata.unlink()
        raw = suite.build_suite("quick", self.settings(N4LA_METHODS="nvfp4"))
        self.assertEqual(len(raw["jobs"]), 2)

    def test_invalid_corpus_is_preflight_error(self):
        file = self.root / "texts/c4_validation_first_2048.json"
        file.write_text(json.dumps(["only one row"]))
        with self.assertRaisesRegex(ValueError, "Invalid frozen"):
            suite.build_suite("quick", self.settings())


if __name__ == "__main__":
    unittest.main()
