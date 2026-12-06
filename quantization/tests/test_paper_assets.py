"""CPU preparation guards; no downloads, model imports or GPU allocations."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from n4la_ae import paper_assets as assets


class PaperAssetsTests(unittest.TestCase):
    def setUp(self):
        identity = patch.object(
            assets,
            "environment_identity",
            return_value={"sha256": "stable-test-identity", "components": {}},
        )
        identity.start()
        self.addCleanup(identity.stop)

    def test_environment_identity_ignores_mapping_order_but_binds_versions_and_native_bytes(
        self,
    ):
        before = {
            "python": "3.11",
            "packages": {"torch": "2.10", "lm_eval": "0.4.11"},
            "native_sha256": "a" * 64,
        }
        reordered = {
            "native_sha256": "a" * 64,
            "packages": {"lm_eval": "0.4.11", "torch": "2.10"},
            "python": "3.11",
        }
        self.assertEqual(
            assets.identity_digest(before), assets.identity_digest(reordered)
        )
        changed = dict(before, packages={"torch": "2.13", "lm_eval": "0.4.11"})
        self.assertNotEqual(
            assets.identity_digest(before), assets.identity_digest(changed)
        )
        self.assertNotEqual(
            assets.identity_digest(before),
            assets.identity_digest(dict(before, native_sha256="b" * 64)),
        )

    def fixture(self, root):
        model, texts = root / "model", root / "texts"
        model.mkdir()
        texts.mkdir()
        calibration = root / "calibration.jsonl"
        calibration.write_text('{"text":"fixture"}\n')
        return dict(
            scope="quality",
            profile="quick",
            models=list(assets.MODELS),
            hf_home=str(root / "hf"),
            work_dir=str(root / "work"),
            calibration=str(calibration),
            texts=str(texts),
            model_inputs={k: {"model_dir": str(model)} for k in assets.MODELS},
            allow_download=False,
        )

    def test_registry_has_exact_paper_35b_and_no_spr_source(self):
        registry = json.loads((assets.ROOT / "recipes/paper_sources.json").read_text())
        self.assertEqual(len(registry["models"]), 6)
        self.assertEqual(
            registry["models"]["qwen3.6-35b-a3b"]["repo"],
            "nvidia/Qwen3.6-35B-A3B-NVFP4",
        )
        for value in [*registry["models"].values(), registry["reasoning"]]:
            self.assertEqual(len(value["revision"]), 40)
            self.assertNotIn("SPR", value["repo"])

    def test_all_local_originals_require_no_download(self):
        with tempfile.TemporaryDirectory() as d:
            config = self.fixture(Path(d))
            with (
                patch(
                    "n4la_ae.paper_identity.warm_external_code",
                    return_value={"fixture": True},
                ),
                patch(
                    "n4la_ae.bootstrap_assets.Assets.model",
                    side_effect=AssertionError("download"),
                ),
            ):
                result = assets._prepare(config)
            self.assertEqual(set(result["model_inputs"]), set(assets.MODELS))
            for row in result["model_inputs"].values():
                self.assertEqual(row["checkpoint"], row["model_dir"])
                self.assertTrue(Path(row["calibration"]).is_file())

    def test_missing_original_fails_without_download_consent(self):
        with tempfile.TemporaryDirectory() as d:
            config = self.fixture(Path(d))
            del config["model_inputs"]["qwen3.6-35b-a3b"]
            with self.assertRaisesRegex(ValueError, "allow_download"):
                assets._prepare(config)

    def test_relabeling_35b_to_old_architecture_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            config = self.fixture(Path(d))
            config["sources"] = {
                "qwen3.6-35b-a3b": {
                    "repo": "nvidia/Qwen3.5-35B-A3B-NVFP4",
                    "revision": "a" * 40,
                }
            }
            with self.assertRaisesRegex(ValueError, "substitution"):
                assets._prepare(config)

    def test_supplied_environment_is_reused_without_pip_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            config = self.fixture(Path(d))
            config["quality_python"] = "/prepared/bin/python"
            with (
                patch("n4la_ae.runtime_env.ensure_runtime"),
                patch.object(
                    assets,
                    "environment_probe",
                    return_value={"cuda_initialized": False},
                ),
                patch.object(assets.subprocess, "run") as run,
            ):
                result = assets.prepare_environments(config)
            run.assert_not_called()
            self.assertTrue(result["environment_receipts"]["quality"]["reused"])

    def test_requested_cuda126_rejects_a_prepared_cuda13_interpreter(self):
        output = json.dumps({"cuda_initialized": False, "torch_cuda": "13.0"})
        with patch.object(
            assets.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, stdout=output),
        ):
            with self.assertRaisesRegex(RuntimeError, "requires CUDA 12.6"):
                assets.environment_probe(sys.executable, "quality", cuda="cu126")

    def test_reused_venv_keeps_interpreter_symlink_and_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            venv = root / "venv"
            subprocess.run(
                [sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True
            )
            config = self.fixture(root)
            config["quality_python"] = str(venv / "bin/python")
            with (
                patch("n4la_ae.runtime_env.ensure_runtime"),
                patch.object(
                    assets,
                    "environment_probe",
                    return_value={"cuda_initialized": False},
                ),
            ):
                result = assets.prepare_environments(config)
            executable = result["quality_python"]
            prefix = subprocess.check_output(
                [executable, "-c", "import sys;print(sys.prefix)"], text=True
            ).strip()
            self.assertEqual(Path(prefix), venv)
            self.assertEqual(executable, str(venv / "bin/python"))

    def test_empty_reasoning_scorer_python_requires_install_opt_in(self):
        with tempfile.TemporaryDirectory() as d:
            config = {
                "scope": "reasoning",
                "profile": "quick",
                "hf_home": str(Path(d) / "hf"),
                "work_dir": d,
            }
            with self.assertRaisesRegex(ValueError, "setup_environment"):
                assets.prepare_environments(config)

    def test_reasoning_only_assets_use_math_python_even_if_quality_default_exists(self):
        with tempfile.TemporaryDirectory() as d:
            config = {
                "scope": "reasoning",
                "hf_home": d,
                "work_dir": d,
                "quality_python": "/wrong/quality/python",
                "environment_receipts": {"math": {"python": "/right/math/python"}},
            }

            def execute(command, **kwargs):
                self.assertEqual(command[0], "/right/math/python")
                Path(command[-1]).write_text(json.dumps(config))

            with (
                patch.object(assets, "prepare_environments", return_value=config),
                patch.object(assets.subprocess, "run", side_effect=execute),
            ):
                assets.prepare_assets(config)

    def test_top_level_reasoning_python_alias_is_forwarded(self):
        with tempfile.TemporaryDirectory() as d:
            config = {
                "scope": "reasoning",
                "profile": "quick",
                "hf_home": d,
                "work_dir": d,
                "reasoning_python": "/prepared/math/python",
            }
            with (
                patch("n4la_ae.runtime_env.ensure_runtime"),
                patch.object(
                    assets,
                    "environment_probe",
                    return_value={"cuda_initialized": False},
                ),
            ):
                result = assets.prepare_environments(config)
            self.assertEqual(
                result["reasoning"]["python"]["math"], "/prepared/math/python"
            )

    def task_fixture(self, root, with_response=False):
        root.mkdir()
        row = {
            "question_id": 0,
            "repeat": 0,
            "seed": 123,
            "gold": "A",
            "prompt": "Fixture question",
        }
        row["prompt_hash"] = hashlib.sha256(row["prompt"].encode()).hexdigest()
        if with_response:
            row["response"] = "Old output must never enter new inputs"
        data = root / "gpqa_diamond.jsonl"
        data.write_text(json.dumps(row) + "\n")
        profile = json.loads(
            (assets.ROOT / "recipes/reasoning_profiles.json").read_text()
        )
        manifest = {
            "schema_version": 1,
            "tasks": {
                "gpqa_diamond": {
                    "dataset_revision": "unrecovered-owner-archive",
                    "split": "train",
                    "prompt_source": "explicit owner-preserved response-free requests",
                    "scorer": profile["tasks"]["gpqa_diamond"]["scorer"],
                }
            },
        }
        (root / "manifest.json").write_text(json.dumps(manifest))
        return data

    def test_provided_task_export_is_verified_and_merged_without_network(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "source"
            data = self.task_fixture(source)
            provided = assets.provided_task_inputs(
                {"task_inputs": {"gpqa_diamond": str(source)}},
                ["gpqa_diamond"],
                "quick",
                2,
            )
            target = root / "merged"
            assets.merge_reasoning_tasks(
                target, None, provided, ["gpqa_diamond"], "quick", 2
            )
            self.assertEqual((target / data.name).read_bytes(), data.read_bytes())
            manifest = json.loads((target / "manifest.json").read_text())
            self.assertFalse(manifest["historical_paper_identity_established"])
            self.assertEqual(
                manifest["tasks"]["gpqa_diamond"]["input_origin"],
                "provided_verified_response_free_export",
            )

    def test_provided_raw_responses_and_small_full_grids_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            bad = root / "bad"
            self.task_fixture(bad, with_response=True)
            with self.assertRaisesRegex(ValueError, "response-free"):
                assets.provided_task_inputs(
                    {"task_inputs": {"gpqa_diamond": str(bad)}},
                    ["gpqa_diamond"],
                    "quick",
                    2,
                )
            tiny = root / "tiny"
            self.task_fixture(tiny)
            with self.assertRaisesRegex(ValueError, "198 questions"):
                assets.provided_task_inputs(
                    {"task_inputs": {"gpqa_diamond": str(tiny)}},
                    ["gpqa_diamond"],
                    "full",
                    2,
                )

    def test_provided_task_changed_after_verification_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "source"
            data = self.task_fixture(source)
            provided = assets.provided_task_inputs(
                {"task_inputs": {"gpqa_diamond": str(source)}},
                ["gpqa_diamond"],
                "quick",
                2,
            )
            data.write_text(data.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "changed during"):
                assets.merge_reasoning_tasks(
                    root / "merged", None, provided, ["gpqa_diamond"], "quick", 2
                )


if __name__ == "__main__":
    unittest.main()
