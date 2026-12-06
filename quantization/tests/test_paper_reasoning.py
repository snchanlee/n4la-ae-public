"""Reasoning planning and honest coverage checks without inference."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from n4la_ae.paper_reasoning import (
    collect_reasoning,
    leased_numeric_selector,
    plan_reasoning,
    worker,
)


class PaperReasoningTests(unittest.TestCase):
    def config(self):
        return {
            "profile": "quick",
            "hf_home": "/prepared/hf",
            "work_dir": "/prepared/work",
            "reasoning": {
                "nvfp4": "/prepared/nvfp4",
                "model_dir": "/prepared/model",
                "calibration": "/prepared/calibration.jsonl",
                "tasks_dir": "/prepared/tasks",
                "python": {
                    "math": "/env/math/python",
                    "lighteval": "/env/light/python",
                },
            },
        }

    def test_full_plan_separates_scorers_and_generates_before_evaluation(self):
        config = self.config()
        config["profile"] = "full"
        plan = plan_reasoning(config, "/prepared/output")
        self.assertEqual(
            [s["name"] for s in plan["stages"]], ["generate", "math", "lighteval"]
        )
        self.assertEqual(len(plan["tasks"]), 5)
        self.assertTrue(all(s["gpu_count"] == 1 for s in plan["stages"]))
        self.assertFalse(plan["paper_protocol_identity_established"])

    def test_full_plan_refuses_short_generation_and_question_caps(self):
        for cap in ({"limit": 2}, {"max_new_tokens": 1024}, {"context_tokens": 4096}):
            config = self.config()
            config["profile"] = "full"
            config["reasoning"].update(cap)
            with self.assertRaises(ValueError):
                plan_reasoning(config, "/prepared/output")

    def test_quick_aliases_preserve_requested_budget(self):
        config = self.config()
        config["reasoning"].update(limit=3, max_new_tokens=2048)
        plan = plan_reasoning(config, "/prepared/output")
        self.assertEqual(plan["config"]["reasoning"]["quick_limit"], 3)
        self.assertEqual(plan["config"]["reasoning"]["quick_tokens"], 2048)

    def test_each_scorer_exposes_its_private_build_tools(self):
        config = self.config()
        config["profile"] = "full"
        with patch.dict("os.environ", {"PATH": "/usr/bin:/bin"}):
            plan = plan_reasoning(config, "/prepared/output")
        for stage in plan["stages"]:
            expected = "/env/light" if stage["name"] == "lighteval" else "/env/math"
            self.assertEqual(stage["env"]["PATH"], expected + ":/usr/bin:/bin")
            self.assertEqual(stage["env"]["MAX_JOBS"], "2")

    def test_arbitrary_preexisting_spr_cannot_replace_our_pruner(self):
        config = self.config()
        config["reasoning"]["spr"] = "/downloaded/spr"
        with self.assertRaisesRegex(ValueError, "our pruner"):
            plan_reasoning(config, "/prepared/output")

    def test_generation_calls_real_bootstrap_contract_not_a_noop_spec(self):
        with tempfile.TemporaryDirectory() as d:
            plan = plan_reasoning(self.config(), d)

            def generate(spec, assets):
                self.assertEqual(spec["schema_version"], 1)
                self.assertIn("reasoning32b", spec["models"])
                self.assertIn("math", assets["reasoning_configs"])
                return {"reasoning_generation": {"identity": "new-pruner-run"}}

            with (
                patch(
                    "n4la_ae.paper_reasoning.leased_numeric_selector", return_value={}
                ),
                patch("n4la_ae.bootstrap_reasoning.generate", side_effect=generate),
            ):
                worker(plan, "generate")
            self.assertEqual(
                json.loads(Path(plan["generated_assets"]).read_text())[
                    "reasoning_generation"
                ]["identity"],
                "new-pruner-run",
            )

    def test_selector_checks_actual_held_uuid_without_fake_jeus_variables(self):
        uuid = "GPU-11111111-1111-1111-1111-111111111111"
        env = {
            "N4LA_PAPER_LEASED_UUIDS": json.dumps([uuid]),
            "CUDA_VISIBLE_DEVICES": uuid,
        }
        audit = leased_numeric_selector(env, lambda: "1, " + uuid + "\n", lambda: uuid)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(audit["physical_index"], 1)
        self.assertNotIn("JEUS_GPU_LEASE", env)
        with self.assertRaisesRegex(ValueError, "another GPU"):
            leased_numeric_selector(
                env, lambda: "1, " + uuid + "\n", lambda: "GPU-other"
            )

    def test_selector_refuses_missing_or_mismatched_lease_proof(self):
        with self.assertRaisesRegex(ValueError, "held-lease proof"):
            leased_numeric_selector({})
        env = {"N4LA_PAPER_LEASED_UUIDS": '["GPU-a"]', "CUDA_VISIBLE_DEVICES": "GPU-b"}
        with self.assertRaisesRegex(ValueError, "does not match"):
            leased_numeric_selector(env, lambda: "0, GPU-a\n", lambda: "GPU-a")

    def completed_fixture(self, root, profile="quick"):
        config = self.config()
        config["profile"] = profile
        config["reasoning"]["tasks"] = ["math500"]
        plan = plan_reasoning(config, root)
        Path(plan["generated_assets"]).write_text(
            json.dumps(
                {
                    "reasoning_generation": {
                        "identity": "fresh",
                        "label": "controlled_regeneration_with_our_pruner",
                    }
                }
            )
        )
        result = {
            "status": (
                "quick_limited_complete"
                if profile == "quick"
                else "full_frozen_input_complete"
            ),
            "summaries": [
                {
                    "variant": v,
                    "task": "math500",
                    "questions": 2,
                    "repeats": 1,
                    "responses": 2,
                    "accuracy_pct": 50.0,
                }
                for v in ["nvfp4", "spr-1:4"]
            ],
        }
        path = Path(plan["stages"][1]["result_file"])
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(result))
        path.with_name("summary.json").write_text(json.dumps(result))
        return plan, result, path

    def test_quick_completion_keeps_limited_label_and_both_variants(self):
        with tempfile.TemporaryDirectory() as d:
            plan, _, _ = self.completed_fixture(Path(d))
            result = collect_reasoning(plan)
            self.assertTrue(result["limited_check"])
            self.assertFalse(result["paper_protocol_identity_established"])

    def test_tiny_result_cannot_be_labeled_full_reasoning(self):
        with tempfile.TemporaryDirectory() as d:
            plan, _, _ = self.completed_fixture(Path(d), "full")
            with self.assertRaisesRegex(ValueError, "response counts"):
                collect_reasoning(plan)

    def test_one_variant_is_not_paired_reasoning_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            plan, result, path = self.completed_fixture(Path(d))
            result["summaries"] = result["summaries"][:1]
            path.write_text(json.dumps(result))
            path.with_name("summary.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "variant/task"):
                collect_reasoning(plan)


if __name__ == "__main__":
    unittest.main()
