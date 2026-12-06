"""Synthetic CPU-only tests for pinned-HF request preparation."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from n4la_ae.bootstrap_tasks import prepare_reasoning_tasks
from n4la_ae.reasoning_inputs import read_requests

ROOT = Path(__file__).resolve().parents[1]


class Tokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "<bos><user>" + messages[0]["content"] + "</user><assistant><think>\n"


class BootstrapTaskTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.tokenizer = self.root / "tokenizer"
        self.tokenizer.mkdir()
        (self.tokenizer / "tokenizer_config.json").write_text(
            '{"chat_template":"test-only"}'
        )
        self.revision = "a" * 40
        self.calls = []

    def tearDown(self):
        self.temporary.cleanup()

    def loader(self, task, config, split):
        self.calls.append((task, config, split))
        if task == "mmlu":
            count = 5 if split == "dev" else 2
            rows = [
                {
                    "question": f"Q{i}",
                    "choices": ["one", "two", "three", "four"],
                    "answer": i % 4,
                    "subject": "abstract_algebra",
                }
                for i in range(count)
            ]
        elif task == "gsm8k":
            count = 20 if split == "train" else 1319
            rows = [
                {"question": f"Compute {i}+1", "answer": f"Calculation {i}\n#### {i+1}"}
                for i in range(count)
            ]
        elif task == "gpqa_diamond":
            rows = [
                {
                    "Question": f"Question {i}",
                    "Correct Answer": "right",
                    "Incorrect Answer 1": "wrong1",
                    "Incorrect Answer 2": "wrong2",
                    "Incorrect Answer 3": "wrong3",
                }
                for i in range(198)
            ]
        else:
            count = 500 if task == "math500" else 30
            rows = [
                {"problem": f"Compute {i}+1", "answer": str(i + 1)}
                for i in range(count)
            ]
        return rows, self.revision

    def prepare(self, tasks, profile="quick", name="inputs", loader=None):
        return prepare_reasoning_tasks(
            self.root / name,
            self.tokenizer,
            tasks,
            profile,
            2,
            loader or self.loader,
            tokenizer=Tokenizer(),
        )

    def rows(self, output, task):
        return [
            json.loads(line)
            for line in (output / (task + ".jsonl")).read_text().splitlines()
        ]

    def test_all_five_quick_protocols_and_provenance(self):
        tasks = ["math500", "mmlu", "gsm8k", "gpqa_diamond", "aime24"]
        output = self.prepare(tasks)
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertFalse(manifest["historical_paper_identity_established"])
        for task in tasks:
            rows = self.rows(output, task)
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["repeat"] == 0 for row in rows))
            for row in rows:
                self.assertEqual(
                    row["prompt_hash"],
                    hashlib.sha256(row["prompt"].encode()).hexdigest(),
                )
                self.assertNotIn("response", row)
            self.assertEqual(manifest["tasks"][task]["dataset_revision"], self.revision)
        mmlu = self.rows(output, "mmlu")[0]
        self.assertEqual(mmlu["prompt"].count("Answer:"), 6)
        self.assertTrue(mmlu["prompt"].endswith("Answer:"))
        self.assertNotIn("<think>", mmlu["prompt"])
        self.assertEqual(len(mmlu["fewshot_ids"]), 5)
        gpqa = self.rows(output, "gpqa_diamond")[0]
        self.assertEqual(gpqa["gold"], "ABCD"[gpqa["option_permutation"].index(0)])
        self.assertIn("<think>", self.rows(output, "math500")[0]["prompt"])

    def test_full_math_and_aime_exact_grid_and_seeds(self):
        output = self.prepare(["math500", "aime24"], "full")
        self.assertEqual(len(self.rows(output, "math500")), 2500)
        self.assertEqual(len(self.rows(output, "aime24")), 1920)
        first = [row for row in self.rows(output, "aime24") if row["question_id"] == 0]
        self.assertEqual({row["repeat"] for row in first}, set(range(64)))
        self.assertEqual(len({row["seed"] for row in first}), 64)
        self.assertEqual(len({row["prompt"] for row in first}), 1)

    def test_full_gsm_varied_exemplars_greedy_repeats(self):
        output = self.prepare(["gsm8k"], "full")
        rows = self.rows(output, "gsm8k")
        self.assertEqual(len(rows), 1319 * 5)
        first = [row for row in rows if row["question_id"] == 0]
        self.assertEqual(len({tuple(row["fewshot_ids"]) for row in first}), 5)
        self.assertEqual(len({row["fewshot_seed"] for row in first}), 5)
        self.assertEqual(len({row["prompt"] for row in first}), 5)
        self.assertEqual({row["gold"] for row in first}, {"1"})

    def test_exact_resume_checks_all_file_hashes(self):
        output = self.prepare(["math500"])
        before = (output / "manifest.json").read_bytes()
        self.assertEqual(self.prepare(["math500"]), output)
        self.assertEqual((output / "manifest.json").read_bytes(), before)
        (output / "math500.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "hash changed"):
            self.prepare(["math500"])

    def test_changed_source_identity_cannot_overwrite(self):
        output = self.prepare(["math500"])
        before = (output / "manifest.json").read_bytes()
        self.revision = "b" * 40
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.prepare(["math500"])
        self.assertEqual((output / "manifest.json").read_bytes(), before)

    def test_wrong_full_count_and_moving_revision_refused(self):
        def small(task, config, split):
            return [{"problem": "x", "answer": "1"}], self.revision

        with self.assertRaisesRegex(ValueError, "exactly 500"):
            self.prepare(["math500"], "full", loader=small)
        self.assertFalse((self.root / "inputs").exists())
        self.revision = "main"
        with self.assertRaisesRegex(ValueError, "immutable revision"):
            self.prepare(["math500"])

    def test_missing_gsm_answer_delimiter_cannot_publish(self):
        def broken(task, config, split):
            rows, revision = self.loader(task, config, split)
            if split == "test":
                rows[0]["answer"] = "not a final answer"
            return rows, revision

        with self.assertRaisesRegex(ValueError, "delimiter"):
            self.prepare(["gsm8k"], loader=broken)
        self.assertFalse((self.root / "inputs").exists())

    def test_reader_accepts_generated_requests(self):
        output = self.prepare(["mmlu", "gpqa_diamond"])
        profile = json.loads((ROOT / "recipes/reasoning_profiles.json").read_text())
        rows, _ = read_requests(
            output, ["mmlu", "gpqa_diamond"], profile, "quick", 2, 1
        )
        self.assertEqual(len(rows), 4)


if __name__ == "__main__":
    unittest.main()
