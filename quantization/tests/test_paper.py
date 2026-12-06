import argparse
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from n4la_ae import paper, paper_execution


def arguments(**overrides):
    values = dict(
        config=None,
        scope=None,
        profile=None,
        work_dir=None,
        hf_home=None,
        models=None,
        methods=None,
        gpus=None,
        non_interactive=True,
        plan=False,
        check=False,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


class PaperTests(unittest.TestCase):
    def test_registered_original_payload_and_metadata_are_verified(self):
        import hashlib

        from n4la_ae import paper_identity

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = root / "model"
            model.mkdir()
            raw = b'{"model_type":"qwen3"}'
            (model / "config.json").write_bytes(raw)
            (model / "model.safetensors").write_bytes(b"1234")
            expected = {
                "repo": "official/test",
                "revision": "a" * 40,
                "metadata": {
                    "config.json": {
                        "bytes": len(raw),
                        "git_sha1": hashlib.sha1(
                            b"blob " + str(len(raw)).encode() + b"\0" + raw
                        ).hexdigest(),
                    }
                },
                "hf_weights": {
                    "model.safetensors": {
                        "bytes": 4,
                        "sha256": hashlib.sha256(b"1234").hexdigest(),
                    }
                },
            }
            (root / "recipes").mkdir()
            (root / "recipes/paper_identity.json").write_text(
                json.dumps({"models": {"test": expected}})
            )
            with patch.object(paper_identity, "ROOT", root):
                self.assertTrue(
                    paper_identity.verify_identity("test", model, model, payload=True)[
                        "full_weight_sha256_verified"
                    ]
                )
                (model / "model.safetensors").write_bytes(b"5678")
                with self.assertRaisesRegex(ValueError, "SHA256 differs"):
                    paper_identity.verify_identity("test", model, model, payload=True)
                (model / "config.json").write_bytes(raw.replace(b"qwen3", b"llama"))
                with self.assertRaisesRegex(ValueError, "Wrong paper model"):
                    paper_identity.verify_identity("test", model, model)

    def test_network_policy_is_authoritative(self):
        import os

        from n4la_ae.paper_quality import network_policy

        keys = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")
        with patch.dict(os.environ, {}, clear=True):
            network_policy({"allow_network": False})
            self.assertTrue(all(os.environ[k] == "1" for k in keys))
            network_policy({"allow_network": True})
            self.assertTrue(all(k not in os.environ for k in keys))

    def test_planning_failure_does_not_poison_resume_directory(self):
        from n4la_ae import paper_assets, paper_quality

        with tempfile.TemporaryDirectory() as d:
            config = {
                "work_dir": d,
                "hf_home": d,
                "lease_dir": d,
                "gpus": ["0"],
                "scope": "quality",
                "profile": "quick",
                "models": ["qwen3-8b"],
                "methods": ["nvfp4"],
                "ratio": "1:4",
            }
            with (
                patch.object(paper_assets, "prepare_assets", return_value=config),
                patch.object(paper, "fingerprint", return_value="source"),
            ):
                with patch.object(
                    paper_quality, "plan_quality", side_effect=ValueError("bad input")
                ):
                    with self.assertRaisesRegex(ValueError, "bad input"):
                        paper.run(config)
                target = Path(d) / "runs/qwen3-8b--nvfp4/attempt-001"
                self.assertFalse(target.exists())
                with (
                    patch.object(
                        paper_quality, "plan_quality", return_value={"stages": []}
                    ),
                    patch.object(
                        paper_quality,
                        "collect_quality",
                        return_value={"accuracy_scope": "limited"},
                    ),
                ):
                    result = paper.run(config, resume=True)
                self.assertEqual(result["status"], "complete")

    def test_all_six_models_and_five_reasoning_tasks_are_planned(self):
        config = paper.configuration(arguments(plan=True, profile="full"), environ={})
        result = paper.outline(config)
        self.assertEqual(len(result["cases"]), 13)
        self.assertEqual(
            {x["model"] for x in result["cases"] if x["kind"] == "quality"},
            set(paper.MODELS),
        )
        self.assertEqual(set(result["cases"][-1]["tasks"]), set(paper.TASKS))
        self.assertIn("complete", result["accuracy"])

    def test_quick_defaults_to_one_small_ppl_only_case(self):
        config = paper.configuration(arguments(plan=True), environ={})
        plan = paper.outline(config)
        self.assertEqual(
            [(c["model"], c["method"]) for c in plan["cases"]], [("qwen3-8b", "nvfp4")]
        )
        self.assertTrue(config["ppl_only"])
        self.assertIsNone(config["acc_limit"])
        self.assertIn("skipped", plan["accuracy"])
        both = paper.configuration(arguments(plan=True, models="all"), environ={})
        self.assertEqual(both["models"], ["qwen3-8b", "nano9b"])
        with self.assertRaisesRegex(ValueError, "Quick supports"):
            paper.configuration(arguments(plan=True, scope="reasoning"), environ={})

    def test_full_cannot_mislabel_quick_caps(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            for extra in (
                {"acc_limit": 2},
                {"ppl_windows": 1},
                {"reasoning": {"limit": 2}},
                {"reasoning": {"max_new_tokens": 1024}},
            ):
                p.write_text(json.dumps({"profile": "full", **extra}))
                with self.assertRaises(ValueError):
                    paper.configuration(arguments(config=p), environ={})

    def test_credentials_are_never_copied_to_experiment_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(json.dumps({"reasoning": {"hf_token": "test-secret"}}))
            with self.assertRaisesRegex(ValueError, "environment"):
                paper.configuration(arguments(config=p), environ={})

    def test_same_size_input_mutation_changes_binding(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "weights.safetensors"
            p.write_bytes(b"1234")
            config = {
                "work_dir": d,
                "model_inputs": {"qwen3-8b": {"checkpoint": str(p)}},
            }
            case = {"kind": "quality", "model": "qwen3-8b"}
            before = paper.case_input_hashes(config, case)
            p.write_bytes(b"5678")
            self.assertNotEqual(before, paper.case_input_hashes(config, case))

    def test_occupied_gpu_releases_probe_lock(self):
        import fcntl

        with tempfile.TemporaryDirectory() as d:
            config = {"gpus": ["0"], "lease_dir": d}
            with patch.object(
                paper_execution,
                "gpu_inventory",
                return_value={"GPU-test": {"index": "0"}},
            ), patch.object(
                paper_execution.subprocess,
                "check_output",
                side_effect=["GPU-test, 123\n", ""],
            ):
                with self.assertRaisesRegex(ValueError, "compute processes"):
                    with paper_execution.leases(config, 1):
                        self.fail("GPU with a compute process was admitted")
                with paper_execution.leases(config, 1) as (uuids, _):
                    self.assertEqual(uuids, ["GPU-test"])
            with (Path(d) / "GPU-test.lock").open("a") as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_real_failed_child_preserves_failed_receipt(self):
        @contextmanager
        def no_gpu(config, count):
            yield [], []

        with tempfile.TemporaryDirectory() as d:
            config = {"work_dir": d, "hf_home": d, "workers": 1}
            stage = {
                "name": "failure",
                "gpu_count": 0,
                "argv": [
                    sys.executable,
                    "-c",
                    "import time;time.sleep(.05);raise SystemExit(7)",
                ],
            }
            output = Path(d) / "stage"
            with (
                patch.object(
                    paper_execution,
                    "admit",
                    return_value={"memory": None, "budget_bytes": 1 << 30},
                ),
                patch.object(paper_execution, "leases", no_gpu),
                patch.object(paper_execution, "memory_snapshot", return_value=None),
            ):
                with self.assertRaisesRegex(ValueError, "Stage failed"):
                    paper_execution.execute_stage(config, stage, output)
            record = json.loads((output / "state.json").read_text())
            self.assertEqual(record["status"], "failed_preserved")
            self.assertEqual(record["exit_code"], 7)


if __name__ == "__main__":
    unittest.main()
