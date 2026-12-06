import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools.freeze_reasoning_inputs import freeze


def write_source(path, count=500, *, prompt_suffix="", response=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for qid in range(count):
            for repeat in range(5):
                prompt = f"Synthetic question {qid}{prompt_suffix}"
                row = {
                    "question_id": qid,
                    "repeat": repeat,
                    "prompt": prompt,
                    "gold": "1",
                    "seed": 24680 + 100000 * repeat + qid,
                    "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
                    "extra": "drop me",
                }
                if response:
                    row["response"] = "must not be exported"
                stream.write(json.dumps(row) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_manifest(root, *, count=500, paired=False, mismatch=False, bad_sha=False):
    raw = root / "raw"
    sha = write_source(raw / "primary.jsonl", count)
    sources = [{"path": "raw/primary.jsonl", "sha256": "0" * 64 if bad_sha else sha}]
    paired_sources = []
    if paired:
        other_sha = write_source(
            raw / "paired.jsonl", count, prompt_suffix=" mismatch" if mismatch else ""
        )
        paired_sources = [{"path": "raw/paired.jsonl", "sha256": other_sha}]
    manifest = {
        "schema_version": 1,
        "task": "math500",
        "dataset_revision": "synthetic-test-v1",
        "split": "test",
        "prompt_source": "synthetic fixture",
        "sources": sources,
    }
    if paired_sources:
        manifest["paired_sources"] = paired_sources
    manifest_path = root / "inputs.json"
    manifest_path.write_text(json.dumps(manifest))
    return manifest_path


class ReasoningFreezerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_freezes_full_grid_without_responses(self):
        manifest = make_manifest(self.root, paired=True)
        output = self.root / "frozen"
        self.assertEqual(freeze(manifest, output), 2500)
        rows = [
            json.loads(line)
            for line in (output / "math500.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(rows), 2500)
        self.assertEqual((rows[0]["question_id"], rows[0]["repeat"]), (0, 0))
        self.assertNotIn("response", rows[0])
        self.assertNotIn("extra", rows[0])
        self.assertEqual(
            rows[0]["prompt_hash"],
            hashlib.sha256(rows[0]["prompt"].encode()).hexdigest(),
        )
        frozen = json.loads((output / "manifest.json").read_text())
        self.assertIs(frozen["historical_paper_identity_established"], False)
        self.assertTrue(
            all(
                "/" not in item["file"]
                for item in frozen["tasks"]["math500"]["sources"]
            )
        )

    def test_rejects_paired_prompt_mismatch_without_output(self):
        manifest = make_manifest(self.root, paired=True, mismatch=True)
        output = self.root / "frozen"
        with self.assertRaisesRegex(ValueError, "Paired source prompt"):
            freeze(manifest, output)
        self.assertFalse(output.exists())

    def test_rejects_source_hash_mismatch(self):
        manifest = make_manifest(self.root, bad_sha=True)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            freeze(manifest, self.root / "frozen")

    def test_rejects_incomplete_full_grid(self):
        manifest = make_manifest(self.root, count=499)
        with self.assertRaisesRegex(ValueError, "Full math500 requires"):
            freeze(manifest, self.root / "frozen")
        self.assertFalse((self.root / "frozen").exists())

    def test_rejects_existing_output(self):
        manifest = make_manifest(self.root)
        output = self.root / "frozen"
        output.mkdir()
        with self.assertRaisesRegex(ValueError, "must not already exist"):
            freeze(manifest, output)

    def test_rejects_output_overlapping_source_directory(self):
        manifest = make_manifest(self.root)
        with self.assertRaisesRegex(ValueError, "overlaps input"):
            freeze(manifest, self.root / "raw" / "frozen")


if __name__ == "__main__":
    unittest.main()
