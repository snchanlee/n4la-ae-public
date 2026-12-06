"""CPU checks of dispatch, input identity and interrupted-evaluation reuse."""

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n4la_ae import cli, worker

spec = importlib.util.spec_from_file_location(
    "ae_resume_identity",
    ROOT / "runtime/Baselines/UnifiedQuantEval/unified_quant_eval/resume_identity.py",
)
resume = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resume)


class RunnerContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}")
        self.texts = self.root / "texts"
        self.texts.mkdir()
        for name in ("wikitext2_raw_test.json", "c4_validation_first_2048.json"):
            (self.texts / name).write_text("[]")
        self.calib = self.root / "calib.jsonl"
        self.calib.write_text('{"text":"calibration"}\n')
        self.checkpoint = self.root / "checkpoint"
        self.checkpoint.mkdir()

    def args(self, **options):
        values = dict(
            model="qwen3-8b",
            method="nvfp4",
            phase="all",
            ratio="1:4",
            model_dir=self.model,
            checkpoint=None,
            calibration=self.calib,
            texts=self.texts,
            output=self.root / "output",
            workers=1,
            batch_size=1,
            seed=None,
            eager_cache=False,
            no_hash_memo=True,
            allow_network=False,
            ppl_windows=1,
            skip_accuracy=True,
            acc_limit=None,
        )
        values.update(options)
        return SimpleNamespace(**values)

    def test_phases_dispatch_and_nvfp4_quantize_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "supplied packed baseline"):
            cli.plan(self.args(phase="quantize"))
        for method in ("spr", "m2xfp", "msq-a8"):
            for phase in ("quantize", "evaluate", "all"):
                checkpoint = self.checkpoint if method == "spr" else self.calib
                result = cli.plan(
                    self.args(method=method, phase=phase, checkpoint=checkpoint)
                )
                expected = (
                    ["baseline"]
                    if method != "spr"
                    else {
                        "quantize": ["quantize"],
                        "evaluate": ["evaluate"],
                        "all": ["quantize", "evaluate"],
                    }[phase]
                )
                self.assertEqual(result["steps"], expected)
        self.assertEqual(cli.plan(self.args())["steps"], ["evaluate"])

    def test_both_native_and_external_ppl_caps(self):
        p = cli.plan(self.args())
        for external in (False, True):
            flags = worker.evaluation_flags(p, self.root, external)
            for flag in ("--ppl_iters", "--c4_ppl_iters"):
                self.assertEqual(flags[flags.index(flag) + 1], "1")

    def test_recursive_model_code_and_tokenizer_assets_in_identity(self):
        (self.model / "modeling_local.py").write_text("version=1")
        nested = self.model / "shards"
        nested.mkdir()
        (nested / "weights.bin").write_bytes(b"weights")
        (self.model / "tokenizer.tiktoken").write_text("tokenizer")
        cache = self.model / "__pycache__"
        cache.mkdir()
        (cache / "ignored.pyc").write_bytes(b"cache")
        self.assertEqual(
            {str(p.relative_to(self.model)) for p in cli.input_files(self.model)},
            {
                "config.json",
                "modeling_local.py",
                "shards/weights.bin",
                "tokenizer.tiktoken",
            },
        )
        p = cli.plan(self.args())
        p["steps"] = []
        cli.run_job(p, False)
        (self.model / "modeling_local.py").write_text("version=2")
        with self.assertRaisesRegex(ValueError, "Inputs, options or source changed"):
            cli.run_job(p, True)

    def test_executable_wrappers_are_fingerprinted(self):
        root = self.root / "source"
        root.mkdir()
        for name in ("run.py", "worker.py"):
            (root / name).write_text("initial")
        with mock.patch.object(cli, "ROOT", root):
            before = cli.code_fingerprint()
            (root / "worker.py").write_text("changed")
            self.assertNotEqual(cli.code_fingerprint(), before)

    def test_resume_identity_survives_cache_save_to_load_only_with_outer_identity(self):
        saving = dict(
            method="m2xfp", quant_cache_save="tensor.pt", quant_cache_load=None
        )
        loading = dict(
            method="m2xfp", quant_cache_save=None, quant_cache_load="tensor.pt"
        )
        outer = "a" * 64
        self.assertEqual(
            resume.evaluation_resume_id(saving, "m2xfp", outer),
            resume.evaluation_resume_id(loading, "m2xfp", outer),
        )
        self.assertNotEqual(
            resume.evaluation_resume_id(saving, "m2xfp"),
            resume.evaluation_resume_id(loading, "m2xfp"),
        )
        self.assertNotEqual(
            resume.evaluation_resume_id(saving, "m2xfp", outer),
            resume.evaluation_resume_id(saving, "m2xfp", "b" * 64),
        )
        self.assertNotEqual(
            resume.evaluation_resume_id(saving, "m2xfp", outer),
            resume.evaluation_resume_id(saving, "microscopiq_a8", outer),
        )
        with self.assertRaises(ValueError):
            resume.evaluation_resume_id(saving, "m2xfp", "invalid")
        self.assertEqual(
            resume.evaluation_resume_id(saving, "m2xfp"),
            hashlib.sha256(
                json.dumps(saving, sort_keys=True, default=str).encode()
            ).hexdigest()[:24],
        )

    def test_nano_remote_source_digest_is_enforced(self):
        source = self.root / "modeling_nemotron_h.py"
        source.write_text("original")
        cls = type(
            "NemotronHForCausalLM", (), {"__module__": "transformers_modules.test_nano"}
        )
        with (
            mock.patch.dict(
                sys.modules,
                {
                    "transformers_modules.test_nano": SimpleNamespace(
                        __file__=str(source)
                    )
                },
            ),
            mock.patch.object(
                worker, "NANO_SOURCE_SHA256", hashlib.sha256(b"original").hexdigest()
            ),
        ):
            worker.verify_nano_source(cls())
            source.write_text("changed")
            with self.assertRaisesRegex(ValueError, "source revision bytes differ"):
                worker.verify_nano_source(cls())


if __name__ == "__main__":
    unittest.main()
