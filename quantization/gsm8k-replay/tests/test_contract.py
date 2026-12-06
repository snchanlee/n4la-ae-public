"""CPU contract checks. Synthetic rows never represent measured accuracy."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("gsm_replay", ROOT / "run.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def synthetic_grid():
    rows = []
    for repeat in range(5):
        for question in range(1319):
            prompt = f"Synthetic contract fixture {question}"
            rows.append(
                dict(
                    task="gsm8k",
                    question_id=str(question),
                    repeat=repeat,
                    seed=24680 + repeat,
                    prompt=prompt,
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    gold="fixture #### 1",
                    doc={"answer": "fixture #### 1"},
                    doc_hash="synthetic-only",
                    generation_kwargs=copy.deepcopy(runner.GENERATION),
                    historical_prompt_tokens=10,
                )
            )
    return rows


class FrozenInputContract(unittest.TestCase):
    def test_complete_repeat_major_grid(self):
        rows = synthetic_grid()
        self.assertIs(runner.validate_rows(rows), rows)

    def test_reject_scientifically_changed_inputs(self):
        mutations = {
            "seed": lambda rows: rows[0].update(seed=0),
            "prompt": lambda rows: rows[0].update(prompt="changed"),
            "gold": lambda rows: rows[0].update(gold="changed"),
            "generation": lambda rows: rows[0]["generation_kwargs"].update(
                temperature=0.5
            ),
            "token_count": lambda rows: rows[0].update(historical_prompt_tokens=0),
            "generated_output": lambda rows: rows[0].update(response="forbidden"),
            "duplicate": lambda rows: rows.__setitem__(1, copy.deepcopy(rows[0])),
            "order": lambda rows: rows.reverse(),
            "missing": lambda rows: rows.pop(),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                rows = synthetic_grid()
                mutate(rows)
                with self.assertRaises(ValueError):
                    runner.validate_rows(rows)

    def test_manifest_rejects_external_path_and_unregistered_bytes(self):
        manifest = dict(
            schema="n4la-exact-historical-gsm8k-inputs-v1",
            status="verified_paper_linked_inputs",
            responses_exported=False,
            questions=1319,
            repeats=5,
            requests=6595,
            input_file="../outside.jsonl",
        )
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for filename in ("../outside.jsonl", "/outside.jsonl", "gsm8k.jsonl"):
                with self.subTest(filename=filename):
                    manifest["input_file"] = filename
                    (folder / "manifest.json").write_text(json.dumps(manifest))
                    (folder / "gsm8k.jsonl").write_text("{}\n")
                    with self.assertRaises(ValueError):
                        runner.load_inputs(folder)


class RuntimeContract(unittest.TestCase):
    def test_original_backend_and_registered_snapshot(self):
        hashes = runner.source_hashes()
        self.assertEqual(hashes["scripts/bfp8_accuracy_backend.py"], runner.BACKEND_SHA)
        registered = runner.read(ROOT / "registered_nvfp4.json")
        self.assertEqual(
            registered["revision"], "df352b5db7612ac35b6e6a0c4ceafff5608befd6"
        )
        self.assertEqual(len(registered["files"]), 11)

    def test_engine_preserves_paper_linked_generation_limits(self):
        settings = runner.engine_kwargs(Path("reviewer-model"))
        self.assertEqual(settings["tensor_parallel_size"], 2)
        self.assertEqual(settings["max_model_len"], 40960)
        self.assertEqual(settings["max_num_seqs"], 32)
        self.assertEqual(settings["max_num_batched_tokens"], 4096)
        self.assertEqual(settings["seed"], 1234)
        self.assertEqual(settings["dtype"], "bfloat16")

    def test_spr_export_contract_and_movable_generation_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            config = dict(
                model_type="qwen2",
                num_hidden_layers=64,
                hidden_size=5120,
                quantization_config=dict(
                    quant_method="compressed-tensors",
                    format="nvfp4-pack-quantized",
                    kv_cache_scheme=None,
                    ignore=["lm_head"],
                ),
            )
            (folder / "config.json").write_text(json.dumps(config))
            (folder / "fixture.safetensors").write_bytes(b"CPU fixture, no tensors")
            metadata = dict(
                packed_weight_count=448,
                replaced_tensor_count=1344,
                aligned_fused_group_count=128,
                generation_label="controlled_regeneration_with_our_pruner",
                pruned="movable-generation-s1of4f",
            )
            (folder / "spr_export.json").write_text(json.dumps(metadata))
            _, hashes = runner.validate_model(folder, "spr-1:4")
            self.assertIn("fixture.safetensors", hashes)
            with self.assertRaises(ValueError):
                runner.validate_model(folder, "nvfp4")
            metadata["packed_weight_count"] = 447
            (folder / "spr_export.json").write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                runner.validate_model(folder, "spr-1:4")


if __name__ == "__main__":
    unittest.main()
