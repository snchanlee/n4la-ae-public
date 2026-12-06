"""Reject wrong 70B identities/layouts without allocating a large model."""

import copy
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from n4la_ae import large_preflight as large
from n4la_ae import model_loading, planning
from n4la_ae.common import ROOT


def complete_headers():
    headers = {}
    for name, (outputs, inputs) in large.projection_shapes().items():
        headers[name + ".weight"] = dict(dtype="U8", shape=[outputs, inputs // 2])
        headers[name + ".weight_scale"] = dict(
            dtype="F8_E4M3", shape=[outputs, inputs // 16]
        )
        headers[name + ".weight_scale_2"] = dict(dtype="F32", shape=[])
    headers["model.layers.0.mlp.down_proj.weight_scale_2"] = dict(
        dtype="BF16", shape=[1]
    )
    for name in ["model.embed_tokens.weight", "lm_head.weight"]:
        headers[name] = dict(dtype="BF16", shape=[128256, 8192])
    return headers


class LargeIdentity(unittest.TestCase):
    def test_architecture_and_custom_code_mismatches_are_rejected(self):
        large.validate_model_config(copy.deepcopy(large.ARCHITECTURE))
        for key, value in [("num_hidden_layers", 32), ("hidden_size", 4096)]:
            config = {**large.ARCHITECTURE, key: value}
            with self.assertRaisesRegex(ValueError, key):
                large.validate_model_config(config)
        with self.assertRaisesRegex(ValueError, "built-in"):
            large.validate_model_config(
                {**large.ARCHITECTURE, "auto_map": {"AutoModel": "custom.Model"}}
            )

    def test_all_projection_triplets_and_embedding_shapes_are_required(self):
        headers = complete_headers()
        self.assertEqual(large.validate_packed_layout(headers), 560)
        for key in [
            "model.layers.79.mlp.down_proj.weight",
            "model.layers.0.self_attn.k_proj.weight_scale",
            "model.layers.0.self_attn.q_proj.weight_scale_2",
            "lm_head.weight",
        ]:
            changed = copy.deepcopy(headers)
            del changed[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                large.validate_packed_layout(changed)
        changed = copy.deepcopy(headers)
        changed["model.layers.0.self_attn.k_proj.weight"]["shape"] = [8192, 4096]
        with self.assertRaisesRegex(ValueError, "packed shape"):
            large.validate_packed_layout(changed)

    def test_bounded_header_reader_rejects_overlaps_and_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "shard.safetensors"
            header = dict(a=dict(dtype="U8", shape=[4], data_offsets=[0, 4]))
            body = json.dumps(header).encode()
            file.write_bytes(struct.pack("<Q", len(body)) + body + b"data")
            actual, _ = large.read_safetensors_header(file)
            self.assertEqual(actual, header)
            header["b"] = dict(dtype="U8", shape=[2], data_offsets=[2, 4])
            body = json.dumps(header).encode()
            file.write_bytes(struct.pack("<Q", len(body)) + body + b"data")
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                large.read_safetensors_header(file)
            file.write_bytes(struct.pack("<Q", 33 * 2**20))
            with self.assertRaisesRegex(ValueError, "header size"):
                large.read_safetensors_header(file)

    def test_full_payload_check_rejects_same_size_wrong_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / "one.safetensors"
            file.write_bytes(b"good")
            expected = hashlib.sha256(b"good").hexdigest()
            with patch.object(large, "SHARD_SPECS", {file.name: (4, expected)}):
                large.verify_payloads(root)
                file.write_bytes(b"evil")
                with self.assertRaisesRegex(ValueError, "payload differs"):
                    large.verify_payloads(root)

    def test_runtime_guard_requires_builtin_class_and_eighty_layers(self):
        kind = type("LlamaForCausalLM", (), {})
        kind.__module__ = "transformers.models.llama.modeling_llama"
        model = kind()
        model.config = SimpleNamespace(to_dict=lambda: dict(large.ARCHITECTURE))
        model.model = SimpleNamespace(layers=[None] * 80)
        self.assertEqual(large.validate_runtime_model(model)["model_layers"], 80)
        model.model.layers.pop()
        with self.assertRaisesRegex(ValueError, "80 layers"):
            large.validate_runtime_model(model)
        kind.__module__ = "transformers_modules.unreviewed"
        with self.assertRaisesRegex(ValueError, "built-in"):
            large.validate_runtime_model(model)


class LargePlanning(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}")
        self.texts = self.root / "texts"
        self.texts.mkdir()
        for name in ["wikitext2_raw_test.json", "c4_validation_first_2048.json"]:
            (self.texts / name).write_text("[]")
        self.calibration = self.root / "calibration.jsonl"
        self.calibration.write_text('{"text":"calibration"}\n')

    def args(self, **overrides):
        values = dict(
            model=large.MODEL_KEY,
            method="nvfp4",
            phase="evaluate",
            ratio="1:4",
            model_dir=self.model,
            checkpoint=None,
            calibration=self.calibration,
            texts=self.texts,
            output=self.root / "output",
            workers=1,
            batch_size=1,
            seed=None,
            eager_cache=False,
            no_hash_memo=False,
            allow_network=False,
            ppl_windows=None,
            skip_accuracy=True,
            acc_limit=None,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_unregistered_methods_and_spr_ratios_fail_before_model_load(self):
        with self.assertRaisesRegex(ValueError, "Method not registered"):
            planning.plan(self.args(method="m2xfp"), root=ROOT)
        with self.assertRaisesRegex(ValueError, "ratio not registered"):
            planning.plan(self.args(method="spr", ratio="1:8"), root=ROOT)

    def test_registered_plan_keeps_full_recipe_and_labels_extension(self):
        with patch.object(
            large, "validate_source", return_value=dict(revision=large.REVISION)
        ):
            plan = planning.plan(
                self.args(method="spr", phase="all"),
                root=ROOT,
                source_fingerprint=lambda: "source",
            )
        self.assertEqual(plan["steps"], ["quantize", "evaluate"])
        self.assertEqual(plan["seed"], 1234)
        self.assertIn("extension study", plan["scope"])
        recipe = plan["recipe"]["pruner_args"]
        self.assertEqual(recipe[recipe.index("--scr_passes") + 1], "24")
        self.assertEqual(recipe[recipe.index("--hess_max_chunks") + 1], "128")
        self.assertEqual(plan["source_identity"]["revision"], large.REVISION)

    def test_alternate_baseline_source_is_rejected(self):
        checkpoint = self.root / "other"
        checkpoint.mkdir()
        with patch.object(large, "validate_source", return_value={}):
            with self.assertRaisesRegex(ValueError, "pinned original"):
                planning.plan(self.args(checkpoint=checkpoint), root=ROOT)


class LoaderContext(unittest.TestCase):
    def test_context_checks_identity_forces_local_code_and_restores_factories(self):
        loader = ModuleType("sms.utils.nvfp4_fast_load")
        config = SimpleNamespace(to_dict=lambda: dict(large.ARCHITECTURE))
        kind = type("LlamaForCausalLM", (), {})
        kind.__module__ = "transformers.models.llama.modeling_llama"
        model = kind()
        model.config = config
        model.model = SimpleNamespace(layers=[None] * 80)
        tokenizer = type("Tokenizer", (), {"__len__": lambda _: 128256})()
        arguments = {}

        def factory(name, result):
            def call(*args, **kwargs):
                arguments[name] = kwargs
                return result

            return call

        factories = [
            SimpleNamespace(from_pretrained=factory("config", config)),
            SimpleNamespace(from_config=factory("model", model)),
            SimpleNamespace(from_pretrained=factory("tokenizer", tokenizer)),
        ]
        loader.AutoConfig, loader.AutoModelForCausalLM, loader.AutoTokenizer = factories
        utils = ModuleType("sms.utils")
        utils.nvfp4_fast_load = loader
        sms = ModuleType("sms")
        sms.utils = utils
        implementation = ModuleType(kind.__module__)
        implementation.__file__ = __file__
        modules = {
            "sms": sms,
            "sms.utils": utils,
            "sms.utils.nvfp4_fast_load": loader,
            kind.__module__: implementation,
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(sys.modules, modules),
            patch.object(large, "validate_source", return_value={}),
            patch.object(large, "verify_payloads") as verified,
        ):
            plan = dict(model_dir=directory, output=directory, hash_memo=True)
            audit = {}
            with self.assertRaisesRegex(RuntimeError, "fixture stop"):
                with model_loading.llama70_native_loader(plan, audit):
                    with self.assertRaisesRegex(ValueError, "different model"):
                        loader.AutoConfig.from_pretrained(Path(directory) / "other")
                    self.assertIs(
                        loader.AutoConfig.from_pretrained(
                            directory, trust_remote_code=True
                        ),
                        config,
                    )
                    self.assertIs(
                        loader.AutoModelForCausalLM.from_config(
                            config, trust_remote_code=True
                        ),
                        model,
                    )
                    self.assertIs(
                        loader.AutoTokenizer.from_pretrained(
                            directory, trust_remote_code=True
                        ),
                        tokenizer,
                    )
                    raise RuntimeError("fixture stop")
            verified.assert_called_once()
            self.assertTrue(
                all(kw["trust_remote_code"] is False for kw in arguments.values())
            )
            self.assertTrue(arguments["config"]["local_files_only"])
            self.assertTrue(arguments["tokenizer"]["local_files_only"])
            self.assertTrue(audit["large_source_identity"]["payload_hashes_verified"])
            self.assertEqual(audit["model_layers"], 80)
            self.assertEqual(
                [loader.AutoConfig, loader.AutoModelForCausalLM, loader.AutoTokenizer],
                factories,
            )


if __name__ == "__main__":
    unittest.main()
