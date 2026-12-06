"""Stage postconditions must reject incomplete or untrustworthy evidence."""

import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from n4la_ae import backends
from n4la_ae.cache_io import fingerprint_file
from n4la_ae.validation import validate_stage


class StageValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.journals = self.out / "eval_resume"
        self.journals.mkdir()
        for corpus in ["wiki", "c4"]:
            (self.journals / (corpus + "_ppl.json")).write_text(
                json.dumps(dict(next_window=1, total_windows=2))
            )
        (self.out / "evaluate.log").write_text("StreamLoad: 0 meta→zero\n")
        self.input = self.out / "source.json"
        self.input.write_text("{}")
        self.record = dict(
            inputs={str(self.input): dict(fingerprint=fingerprint_file(self.input))}
        )
        self.plan = dict(
            phase="evaluate", accuracy=False, acc_limit=None, ppl_windows=1
        )
        self.metrics = dict(ppl=7.0, ppl_c4=15.0)

    def validate(self, audit=None):
        artifacts = []
        validate_stage(
            self.plan,
            self.out,
            "evaluate",
            self.metrics,
            audit if audit is not None else {},
            self.record,
            artifacts,
        )
        return artifacts

    def test_limited_pair_accepts_two_nonempty_journals(self):
        self.assertEqual(set(self.validate()), set(self.journals.glob("*.json")))

    def test_full_run_rejects_partial_ppl_progress(self):
        self.plan["ppl_windows"] = None
        with self.assertRaisesRegex(ValueError, "Incomplete PPL journal"):
            self.validate()

    def test_missing_corpus_and_invalid_ppl_are_rejected(self):
        (self.journals / "c4_ppl.json").unlink()
        with self.assertRaisesRegex(ValueError, "Both PPL journals"):
            self.validate()
        self.metrics["ppl"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid PPL"):
            self.validate()

    def test_missing_parameters_and_absent_loader_audit_are_rejected(self):
        for content in ["StreamLoad: 1 meta→zero\n", "no loader audit"]:
            (self.out / "evaluate.log").write_text(content)
            with self.assertRaisesRegex(ValueError, "zero-filled"):
                self.validate()

    def test_unexercised_native_mamba_and_mutated_input_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "CUDA Mamba route"):
            self.validate(dict(mixers={"layer": dict(cuda_calls=0)}))
        self.input.write_text('{"modified":true}')
        with self.assertRaisesRegex(ValueError, "Original input mutated"):
            self.validate()


class BaselineHashPolicyTests(unittest.TestCase):
    def test_cache_resume_honors_no_hash_memo(self):
        for memo_enabled in (False, True):
            with (
                self.subTest(memo_enabled=memo_enabled),
                tempfile.TemporaryDirectory() as directory,
            ):
                out = Path(directory)
                (out / "quant_cache").mkdir()
                (out / "quant_cache/tensor.pt").write_bytes(b"cache")
                (out / "cache_ready.json").write_text(
                    json.dumps(dict(identity="verified", sha256="digest"))
                )
                (out / "baseline").mkdir()
                (out / "baseline/combined.json").write_text(
                    json.dumps(dict(rows=[dict(evaluation={})]))
                )
                backend = SimpleNamespace(
                    save_quant_cache=lambda *args, **kwargs: None, main=lambda: None
                )
                plan = dict(
                    method="m2xfp",
                    phase="all",
                    checkpoint=None,
                    hash_memo=memo_enabled,
                    model="qwen3-8b",
                    model_dir="local-model",
                    seed=0,
                    texts="texts",
                    batch_size=1,
                    accuracy=False,
                    ppl_windows=1,
                    mmap_cache=True,
                )
                previous = sys.argv
                try:
                    with (
                        mock.patch.dict(
                            sys.modules,
                            {"unified_quant_eval": SimpleNamespace(cli=backend)},
                        ),
                        mock.patch.object(
                            backends, "capture_accuracy", return_value=nullcontext()
                        ),
                        mock.patch.object(
                            backends, "sha256_file", return_value="digest"
                        ) as hash_file,
                        mock.patch.dict(backends.os.environ, {}, clear=False),
                    ):
                        backends.run_baseline(plan, out, {}, dict(identity="verified"))
                        self.assertEqual(
                            hash_file.call_args.kwargs["memo_dir"],
                            out / ".hash_memo" if memo_enabled else None,
                        )
                finally:
                    sys.argv = previous


if __name__ == "__main__":
    unittest.main()
