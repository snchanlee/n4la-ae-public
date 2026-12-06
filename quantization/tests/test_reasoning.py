"""CPU-only reasoning contracts with synthetic frozen prompts and injected models."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from n4la_ae import reasoning_cli as cli  # noqa: E402
from n4la_ae import reasoning_scoring as scoring  # noqa: E402
from n4la_ae import reasoning_worker as worker  # noqa: E402
from n4la_ae.common import ROOT, read, write  # noqa: E402


class FakeTokenizer:
    def encode(self, text, **kwargs):
        return list(range(len(text)))


class FakeBackend:
    tokenizer = FakeTokenizer()
    audit = {"backend": "injected-test-only"}

    def __init__(self, *args):
        self.calls = 0

    def prepare_prompt(self, prompt, task):
        return worker.token_receipt(
            self.tokenizer.encode(prompt, add_special_tokens=False),
            "injected-test-only",
        )

    def generate(self, prompt, spec, cap, seed):
        self.calls += 1
        return dict(
            response="<think>synthetic</think>1",
            generation_tokens=5,
            finish_reason="eos",
        )

    def likelihood(self, prompt):
        return [-1.0, -2.0, -3.0, -4.0]


class ReasoningContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = {
            "N4LA_REASONING_MODEL_DIR": str(self.root / "nvfp4"),
            "N4LA_REASONING_NVFP4": str(self.root / "nvfp4"),
            "N4LA_REASONING_SPR_1_4": str(self.root / "spr"),
            "N4LA_REASONING_TASKS_DIR": str(self.root / "tasks"),
            "N4LA_REASONING_OUTPUT_DIR": str(self.root / "output"),
            "CUDA_VISIBLE_DEVICES": "GPU-test-only",
        }
        profile = read(ROOT / "recipes/reasoning_profiles.json")
        config = dict(
            profile["architecture"],
            quantization_config={
                "quant_method": "compressed-tensors",
                "format": "nvfp4-pack-quantized",
                "kv_cache_scheme": None,
                "ignore": ["lm_head"],
            },
        )
        for name in ("nvfp4", "spr"):
            path = self.root / name
            path.mkdir()
            write(path / "config.json", config)
            if name == "spr":
                write(
                    path / "spr_export.json",
                    dict(
                        packed_weight_count=448,
                        replaced_tensor_count=1344,
                        aligned_fused_group_count=128,
                        pruned="max4_pruned_nvidia_nvfp4_s1of4f",
                    ),
                )
        tasks = self.root / "tasks"
        tasks.mkdir()
        write(
            tasks / "manifest.json",
            {
                "schema_version": 1,
                "tasks": {
                    "math500": {
                        "dataset_revision": "synthetic-test",
                        "split": "test",
                        "prompt_source": "synthetic",
                        "scorer": "math_verify_final_boxed",
                    }
                },
            },
        )
        self.rows = [
            dict(
                question_id=i,
                repeat=0,
                prompt="synthetic\u2028prompt" + str(i),
                gold="1",
                seed=24680 + i,
            )
            for i in range(2)
        ]
        self.write_rows(self.rows)

    def write_rows(self, rows, task="math500"):
        with (self.root / "tasks" / (task + ".jsonl")).open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def settings(self, **updates):
        return cli.Settings(environ=dict(self.env, **updates), interactive=False)

    def test_quick_plan_has_exact_model_and_explicit_limited_scope(self):
        plan = cli.build_plan("quick", self.settings())
        self.assertEqual(plan["model"], "DeepSeek-R1-Distill-Qwen-32B")
        self.assertEqual(plan["request_count"], 2)
        self.assertEqual(plan["max_new_tokens"], 1024)
        self.assertTrue(plan["limited_check"])
        self.assertFalse(plan["paper_protocol_identity_established"])
        self.assertEqual(
            plan["profile"]["activation"]["scale"], "float32_absmax_div_127"
        )
        self.assertEqual(plan["profile"]["tasks"]["aime24"]["repeats"], 64)
        self.assertEqual(plan["profile"]["tasks"]["gsm8k"]["mode"], "greedy")

    def test_vllm_explicit_special_tokens_preserve_string_call_and_verify_engine_ids(
        self,
    ):
        backend = object.__new__(worker.VLLMBackend)
        backend.tokenizer = mock.Mock()
        # A rendered prompt contains BOS; the current string path adds another.
        backend.tokenizer.encode.return_value = [151646, 151646, 42]
        completion = SimpleNamespace(text="answer", token_ids=[7], finish_reason="stop")
        backend.engine = mock.Mock()
        backend.engine.generate.return_value = [
            SimpleNamespace(prompt_token_ids=[151646, 151646, 42], outputs=[completion])
        ]
        module = ModuleType("vllm")
        module.SamplingParams = mock.Mock(side_effect=lambda **kwargs: kwargs)
        spec = read(ROOT / "recipes/reasoning_profiles.json")["tasks"]["math500"]
        with mock.patch.dict(sys.modules, {"vllm": module}):
            result = backend.generate("already-rendered-BOS-prompt", spec, 128, 24680)
            call = backend.engine.generate.call_args
            self.assertEqual(call.args[0], ["already-rendered-BOS-prompt"])
            self.assertEqual(
                call.kwargs["tokenization_kwargs"], {"add_special_tokens": True}
            )
            self.assertEqual(call.args[1], worker.generation_settings(spec, 128, 24680))
            self.assertEqual(result["prompt_tokens"], 3)
            self.assertEqual(
                result["prompt_token_ids_sha256"],
                worker.token_receipt([151646, 151646, 42], "test")[
                    "prompt_token_ids_sha256"
                ],
            )
            backend.tokenizer.encode.assert_called_with(
                "already-rendered-BOS-prompt", add_special_tokens=True
            )
            backend.engine.generate.return_value[0].prompt_token_ids = [151646, 42]
            with self.assertRaisesRegex(ValueError, "Engine prompt token IDs differ"):
                backend.generate("already-rendered-BOS-prompt", spec, 128, 24680)

    def test_real_backend_token_count_guards_context_and_likelihood_uses_wrapper(self):
        plan = cli.build_plan("quick", self.settings())
        plan["context_tokens"] = 130  # cap128 leaves two input tokens.
        directory = self.root / "token-context"
        directory.mkdir()
        backend = FakeBackend()
        backend.prepare_prompt = mock.Mock(
            return_value=worker.token_receipt([151646, 151646, 42], "explicit True")
        )
        backend.generate = mock.Mock(
            side_effect=AssertionError("inference must not run")
        )
        with mock.patch.object(worker, "preflight_scorers"):
            with self.assertRaisesRegex(ValueError, "context/token budget"):
                worker.execute_requests(
                    plan, "nvfp4", "identity", directory, lambda *_: backend
                )
        backend.generate.assert_not_called()
        lm = mock.Mock()
        lm.max_length = 40960
        lm.tok_encode.return_value = [151646, 42]
        lm._encode_pair.return_value = ([151646, 42], [99, 100])
        receipt = worker.likelihood_receipt(lm, "Answer:")
        self.assertEqual(receipt["prompt_tokens"], 2)
        self.assertEqual(receipt["likelihood_max_input_tokens"], 4)
        self.assertEqual(
            lm._encode_pair.call_args_list,
            [mock.call("Answer:", " " + x) for x in "ABCD"],
        )

    def test_mmlu_registered_reserve_boundaries_preserve_original_refusal(self):
        plan = cli.build_plan("quick", self.settings())
        plan["requests"] = [dict(plan["requests"][0], task="mmlu", gold="A")]
        for length, wrapper_limit, accepted in [
            (4094, 40960, True),
            (4095, 40960, False),
            (4094, 4095, False),
        ]:
            lm = mock.Mock()
            lm.max_length = wrapper_limit
            lm.tok_encode.return_value = list(range(length))
            lm._encode_pair.return_value = (list(range(length)), [999])
            backend = object.__new__(worker.VLLMBackend)
            backend.lm = lm
            backend.audit = {"backend": "synthetic-boundary"}
            backend.likelihood = mock.Mock(return_value=[-1, -2, -3, -4])
            directory = self.root / (
                "mmlu-boundary-" + str(length) + "-" + str(wrapper_limit)
            )
            directory.mkdir()
            with mock.patch.object(worker, "preflight_scorers"):
                if accepted:
                    rows, _ = worker.execute_requests(
                        plan, "nvfp4", "identity", directory, lambda *_: backend
                    )
                    self.assertEqual(rows[0]["prompt_tokens"], 4094)
                    self.assertEqual(rows[0]["likelihood_max_input_tokens"], 4095)
                    self.assertEqual(rows[0]["mmlu_effective_context_bound"], 4096)
                    self.assertEqual(rows[0]["likelihood_wrapper_max_length"], 40960)
                    self.assertEqual(rows[0]["mmlu_prompt_reserve_tokens"], 2)
                    backend.likelihood.assert_called_once_with(
                        plan["requests"][0]["prompt"]
                    )
                else:
                    with self.assertRaisesRegex(ValueError, "registered no-truncation"):
                        worker.execute_requests(
                            plan, "nvfp4", "identity", directory, lambda *_: backend
                        )
                    backend.likelihood.assert_not_called()

    def test_load_strategy_defaults_and_propagates_to_vllm(self):
        for strategy in ("eager", "lazy"):
            plan = cli.build_plan(
                "quick", self.settings(N4LA_REASONING_LOAD_STRATEGY=strategy)
            )
            self.assertEqual(plan["safetensors_load_strategy"], strategy)
            module = ModuleType("vllm")
            engine = mock.Mock()
            engine.collective_rpc.return_value = [
                dict(linear_layers=256, expected_layers=256, native_a4_linear=False)
            ]
            module.LLM = mock.Mock(return_value=engine)
            adapter = ModuleType("n4la_ae.reasoning_vllm_backend")
            with (
                mock.patch.dict(
                    sys.modules,
                    {"vllm": module, "n4la_ae.reasoning_vllm_backend": adapter},
                ),
                mock.patch.object(
                    worker.importlib.metadata, "version", return_value="0.18.0"
                ),
                mock.patch.dict(worker.os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
            ):
                worker.VLLMBackend(plan, "nvfp4")
            self.assertEqual(
                module.LLM.call_args.kwargs["safetensors_load_strategy"], strategy
            )
        default = cli.build_plan("quick", self.settings())
        self.assertEqual(default["safetensors_load_strategy"], "eager")
        with self.assertRaisesRegex(ValueError, "load strategy"):
            cli.build_plan("quick", self.settings(N4LA_REASONING_LOAD_STRATEGY="auto"))

    def test_wrong_architecture_or_dense_storage_is_rejected(self):
        config = read(self.root / "nvfp4/config.json")
        config["num_hidden_layers"] = 32
        write(self.root / "nvfp4/config.json", config)
        with self.assertRaisesRegex(ValueError, "Qwen32B"):
            cli.build_plan("quick", self.settings())
        config["num_hidden_layers"] = 64
        config.pop("quantization_config")
        write(self.root / "nvfp4/config.json", config)
        with self.assertRaisesRegex(ValueError, "no BF16 fallback"):
            cli.build_plan("quick", self.settings())

    def test_quantized_kv_cache_and_quantized_lm_head_are_rejected(self):
        config_path = self.root / "nvfp4/config.json"
        config = read(config_path)
        config["quantization_config"]["kv_cache_scheme"] = {"num_bits": 8}
        write(config_path, config)
        with self.assertRaisesRegex(ValueError, "BF16 KV cache"):
            cli.build_plan("quick", self.settings())

        config["quantization_config"]["kv_cache_scheme"] = None
        config["quantization_config"]["ignore"] = []
        write(config_path, config)
        with self.assertRaisesRegex(ValueError, "lm_head to remain excluded"):
            cli.build_plan("quick", self.settings())

    def test_frozen_grid_duplicates_and_missing_full_repeats_rejected(self):
        self.write_rows(self.rows + [self.rows[0]])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            cli.build_plan("quick", self.settings())
        self.write_rows(self.rows)
        with self.assertRaisesRegex(ValueError, "500 questions"):
            cli.build_plan("full", self.settings(N4LA_REASONING_TASKS="math500"))

    def test_full_selected_task_retains_table_budget_and_repeat_grid(self):
        rows = [
            dict(
                question_id=i,
                repeat=r,
                prompt="synthetic",
                gold="1",
                seed=24680 + r * 100000 + i,
            )
            for i in range(500)
            for r in range(5)
        ]
        self.write_rows(rows)
        plan = cli.build_plan(
            "full",
            self.settings(
                N4LA_REASONING_TASKS="math500", N4LA_REASONING_QUICK_TOKENS="1"
            ),
        )
        self.assertEqual(plan["request_count"], 2500)
        self.assertEqual(plan["max_new_tokens"], 32768)
        self.assertFalse(plan["limited_check"])
        self.assertFalse(plan["paper_protocol_identity_established"])

    def test_output_alias_and_duplicate_checkpoint_paths_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlaps"):
            cli.build_plan(
                "quick",
                self.settings(N4LA_REASONING_OUTPUT_DIR=str(self.root / "tasks")),
            )
        with self.assertRaisesRegex(ValueError, "distinct|role provenance"):
            cli.build_plan(
                "quick",
                self.settings(N4LA_REASONING_SPR_1_4=self.env["N4LA_REASONING_NVFP4"]),
            )

    def test_config_allowlist_no_shell_expansion_and_prompt_once(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            cli.Settings({"HF_TOKEN": "not-a-real-token"}, environ={})

        class TTY(io.StringIO):
            def isatty(self):
                return True

        stream = TTY("literal $(touch SHOULD_NOT_EXIST)\n")
        setting = cli.Settings(environ={}, stream=stream)
        with contextlib.redirect_stderr(io.StringIO()):
            a = setting.get("N4LA_REASONING_MODEL_DIR")
            b = setting.get("N4LA_REASONING_MODEL_DIR")
        self.assertEqual(a, b)
        self.assertIn("$(touch", a)
        self.assertFalse((Path.cwd() / "SHOULD_NOT_EXIST").exists())

    def test_length_stop_and_unclosed_aime_are_incorrect_without_optional_grader(self):
        self.assertEqual(
            scoring.score_response("math500", r"\boxed{1}", "1", "length")["correct"], 0
        )
        self.assertEqual(
            scoring.score_response("aime24", r"\boxed{1}", "1", "eos")["correct"], 0
        )
        with mock.patch.object(scoring, "lighteval_score", return_value=1) as grader:
            result = scoring.score_response(
                "aime24", r"wrong \boxed{2}</think>final \boxed{1}", "1", "eos"
            )
        self.assertEqual(result["correct"], 1)
        self.assertNotIn("wrong", grader.call_args.args[1])

    def test_gsm_flexible_extraction_and_mmlu_raw_likelihood(self):
        self.assertEqual(
            scoring.score_response(
                "gsm8k", "thinking 999</think>The answer is $1,234.", "#### 1234", "eos"
            )["correct"],
            1,
        )
        self.assertEqual(scoring.likelihood_score([-1, -2, -3, -4], "A")["correct"], 1)
        with self.assertRaises(ValueError):
            scoring.likelihood_score([float("nan")] * 4, "A")
        self.assertEqual(
            scoring.last_boxed(r"first \boxed{2} last \boxed{\frac{1}{2}}"),
            r"\frac{1}{2}",
        )

    def test_mean_response_accuracy_is_not_best_of_repeats(self):
        rows = [
            dict(
                variant="nvfp4",
                task="aime24",
                question_id=0,
                repeat=i,
                correct=i,
                finish_reason="eos",
            )
            for i in range(2)
        ]
        summary = scoring.summarize_rows(rows)[0]
        self.assertEqual(summary["accuracy_pct"], 50)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            scoring.summarize_rows(rows + [rows[0]])

    def test_worker_unicode_journal_resume_does_not_load_model_twice(self):
        plan = cli.build_plan("quick", self.settings())
        directory = self.root / "journal"
        directory.mkdir()
        self.enterContext(mock.patch.object(worker, "preflight_scorers"))
        self.enterContext(
            mock.patch.object(worker, "score_response", return_value=dict(correct=1))
        )
        with mock.patch.object(
            worker,
            "score_response",
            return_value=dict(correct=1, extracted="1", reason="scored"),
        ):
            values, audit = worker.execute_requests(
                plan, "nvfp4", "identity", directory, FakeBackend
            )
        self.assertEqual(len(values), 2)
        self.assertEqual(len(worker.read_jsonl(directory / "responses.jsonl")), 2)

        def forbidden(*args):
            raise AssertionError("Completed journal reloaded model")

        resumed, audit = worker.execute_requests(
            plan, "nvfp4", "identity", directory, forbidden
        )
        self.assertEqual(resumed, values)
        self.assertTrue(audit["resumed_without_model_load"])
        plan["requests"][0]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "input differs"):
            worker.execute_requests(plan, "nvfp4", "identity", directory, forbidden)

    def test_partial_journal_is_regraded_and_completed_hash_checked_before_model(self):
        from n4la_ae.cache_io import sha256_file

        plan = cli.build_plan("quick", self.settings())
        for request in plan["requests"]:
            request["task"] = "gsm8k"
        directory = self.root / "regrade"
        directory.mkdir()
        values, _ = worker.execute_requests(
            plan, "nvfp4", "identity", directory, FakeBackend
        )
        journal = directory / "responses.jsonl"
        write(
            directory / "completion.json",
            dict(identity="identity", responses_sha256=sha256_file(journal)),
        )
        values[0]["response"] = "</think>999"
        journal.write_text(json.dumps(values[0]) + "\n")
        forbidden = mock.Mock(side_effect=AssertionError("model must not load"))
        with self.assertRaisesRegex(ValueError, "hash/identity differs"):
            worker.execute_requests(plan, "nvfp4", "identity", directory, forbidden)
        self.assertTrue((directory / "completion.json").exists())
        (directory / "completion.json").unlink()
        with self.assertRaisesRegex(ValueError, "fresh grading"):
            worker.execute_requests(plan, "nvfp4", "identity", directory, forbidden)
        forbidden.assert_not_called()
        # Raw MMLU likelihoods, rather than the stored predicted label, decide correctness.
        self.assertEqual(
            worker.regrade_row(
                dict(task="mmlu", loglikelihoods=[-4, -1, -2, -3], gold="A")
            )["correct"],
            0,
        )

    def test_scorer_api_failure_precedes_backend_factory(self):
        plan = cli.build_plan("quick", self.settings())
        directory = self.root / "bad-scorer"
        directory.mkdir()
        forbidden = mock.Mock(side_effect=AssertionError("model must not load"))
        module = ModuleType("math_verify")
        module.parse = mock.Mock(side_effect=TypeError("broken scorer API"))
        module.verify = mock.Mock()
        with mock.patch.dict(sys.modules, {"math_verify": module}):
            with self.assertRaisesRegex(TypeError, "broken scorer API"):
                worker.execute_requests(plan, "nvfp4", "identity", directory, forbidden)
        module.parse.assert_called_once_with(r"\boxed{1}")
        forbidden.assert_not_called()

    def test_mmlu_instance_api_failure_precedes_model_load(self):
        plan = cli.build_plan("quick", self.settings())
        for request in plan["requests"]:
            request["task"] = "mmlu"
        directory = self.root / "bad-mmlu-api"
        directory.mkdir()
        forbidden = mock.Mock(side_effect=AssertionError("model must not load"))
        module = ModuleType("lm_eval.api.instance")
        module.Instance = mock.Mock(side_effect=TypeError("broken Instance API"))
        with mock.patch.dict(sys.modules, {"lm_eval.api.instance": module}):
            with self.assertRaisesRegex(TypeError, "broken Instance API"):
                worker.execute_requests(plan, "nvfp4", "identity", directory, forbidden)
        module.Instance.assert_called_once()
        forbidden.assert_not_called()

    def test_full_sampling_rejects_reused_seed(self):
        rows = [
            dict(question_id=i, repeat=r, prompt="synthetic", gold="1", seed=i)
            for i in range(500)
            for r in range(5)
        ]
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "distinct generation seeds"):
            cli.build_plan("full", self.settings(N4LA_REASONING_TASKS="math500"))

    def test_gsm_full_requires_real_exemplar_and_prompt_variation(self):
        manifest = read(self.root / "tasks/manifest.json")
        manifest["tasks"]["gsm8k"] = dict(
            dataset_revision="synthetic",
            split="test",
            prompt_source="synthetic",
            scorer=read(ROOT / "recipes/reasoning_profiles.json")["tasks"]["gsm8k"][
                "scorer"
            ],
        )
        write(self.root / "tasks/manifest.json", manifest)
        rows = [
            dict(
                question_id=i,
                repeat=r,
                prompt="same frozen prompt",
                gold="1",
                seed=0,
                fewshot_seed=r,
                fewshot_ids=[0, 1, 2, 3, 4],
            )
            for i in range(1319)
            for r in range(5)
        ]
        for change in ("neither", "only_ids", "both"):
            for row in rows:
                if change != "neither":
                    row["fewshot_ids"] = [row["repeat"] * 5 + j for j in range(5)]
                if change == "both":
                    row["prompt"] = "varied frozen prompt " + str(row["repeat"])
            self.write_rows(rows, "gsm8k")
            if change == "both":
                plan = cli.build_plan(
                    "full", self.settings(N4LA_REASONING_TASKS="gsm8k")
                )
                self.assertEqual(plan["request_count"], 6595)
            else:
                with self.assertRaisesRegex(
                    ValueError, "distinct exemplar selections and rendered prompts"
                ):
                    cli.build_plan("full", self.settings(N4LA_REASONING_TASKS="gsm8k"))

    def test_ct_global_scale_inverted_once_and_fused_scales_guarded(self):
        import torch

        from n4la_ae.reasoning_quant import decode_ct_nvfp4

        packed = torch.tensor(
            [[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8
        )
        scales = torch.tensor([[2.0]], dtype=torch.float8_e4m3fn)
        result = decode_ct_nvfp4(packed, scales, torch.tensor([4.0]))
        codebook = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
            dtype=torch.bfloat16,
        )
        self.assertTrue(torch.equal(result, codebook.reshape(1, 16) * 0.5))
        with self.assertRaisesRegex(ValueError, "Unequal"):
            decode_ct_nvfp4(packed, scales, torch.tensor([2.0, 4.0]))
        with self.assertRaisesRegex(ValueError, "Invalid"):
            decode_ct_nvfp4(packed, scales, torch.tensor([0.0]))


if __name__ == "__main__":
    unittest.main()
