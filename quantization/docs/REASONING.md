# Paper reasoning-model verification

This workflow targets **DeepSeek-R1-Distill-Qwen-32B**, the model in paper Table III, paired NVFP4 versus SPR-1:4. It is separate from the two-model Wiki/C4/base-accuracy suite. It includes no HumanEval or execution of generated code.

## Protocol and limits

| Task | Full questions | Responses/question | Execution/scoring |
|---|---:|---:|---|
| MMLU | 14,042 | 1 | Frozen official five-shot, no-chat prompts; four space-prefixed ABCD continuation likelihoods; micro-average accuracy |
| GPQA-Diamond | 198 | 5 | Temperature .6, top-p .95; original LightEval NativeLetters grader |
| GSM8K | 1,319 | 5 | Greedy decoding with distinct frozen five-shot exemplar seeds; post-think flexible-extract exact match |
| AIME 2024 | 30 | 64 | Temperature .6, top-p .95; symmetric post-think LightEval Expr/Latex grader; unclosed thinking scores zero |
| MATH-500 | 500 | 5 | Temperature .6, top-p .95; final balanced boxed answer and math-verify |

Full generation allows 32,768 new tokens with at least 40,960 context tokens. Length-stopped generations score zero. Statistics are mean response correctness and sample SD across per-repeat accuracies, **not best-of-R/pass@R**. Paired differences align question/repeat, prompt hash, gold and seed. No confidence interval or significance claim is synthesized.

The recovered standard MMLU protocol separately registers a 4,096-token context and a two-token reserve. The runner checks the official wrapper's encoding and refuses prompts outside that budget; it also checks the actual wrapper limit. It does not silently crop the frozen five-shot prompt.

The paper's complete original prompt/dataset revision/AIME64 seed identity has not been independently established. Archived workflows include five-repeat diagnostic runs, which cannot be relabeled as the paper's AIME64 result. A full local run is therefore labeled `full_frozen_input_complete`; it never automatically certifies historical Table III reproduction. Quick results are explicitly limited and are not paper-comparable. `recipes/reasoning_profiles.json` records expected paper means as references, not acceptance thresholds.

## Backends

The default `vllm-bfp8` uses the archived numerical BFP8 implementation: signed BFP8 inputs in groups of16, **FP32 absmax/127 scales**, decoded NVFP4 weights and BF16 GEMM. Attention operands, KV cache and lm_head remain BF16. This is accuracy emulation, not a native W4A4 performance benchmark. The worker must report all256 fused Linear layers replaced and `native_a4_linear=false`.

Two integration APIs are supported: the original `NvFp4LinearKernel` API, and an explicitly version-checked vLLM0.18.0 adapter. The latter decodes raw compressed-tensors storage before native layout conversion, inverts the raw CT global-scale divisor exactly once, and rejects unequal fused global scales. It never silently switches to a native A4 kernel. vLLM0.18.0 requires a **numeric** `CUDA_VISIBLE_DEVICES`; retain the host's UUID lease and use its independently verified index. Verify that the selected PyTorch build supports the GPU architecture before loading the 32B model.

`N4LA_REASONING_LOAD_STRATEGY` selects `eager` (default) or `lazy` safetensors loading and is included in the plan/resume identity. The vLLM backend receives this option directly. Eager loading avoids small remote page-fault reads on NFS/SSHFS/Lustre; admit sufficient host RAM for the selected checkpoint. Lazy loading may suit local storage. This option changes file loading, not the quantization arithmetic.

`native-hf` is an alternate implementation for NVIDIA packed U8 `weight` + `weight_scale` + `weight_scale_2` storage only. It refuses compressed-tensors storage, verifies the Qwen32B architecture, forbids meta-to-zero loading, and checks448 activation hooks excluding lm_head. It is not substituted automatically for vLLM.

Both backends check qwen2/64layers/hidden5120 architecture. This alone is not proof of historical weight identity; source file hashes are recorded. A vLLM SPR export must have `spr_export.json` identifying the validated448-weight/1344-tensor/128-aligned-group SPR1:4 export. NVFP4 and SPR paths must be distinct, and an SPR export cannot be supplied as the reference.

The vLLM string path explicitly uses `add_special_tokens=True`, matching the inspected vLLM 0.18 default used by the real quick check. The recovered tokenizer adds BOS even though the rendered string already starts with BOS, so this path currently has two BOS tokens. The recovered generator also passed strings without an override, but its historical tokenizer implementation has not been established. Current code checks the engine's actual prompt token IDs and records their count/hash. The tested older snapshot's prompt count was one token low; its immutable journals retain that value with a separate reconstruction receipt. The alternate native-HF generation path explicitly uses `add_special_tokens=False`; it is a distinct backend protocol.

## Frozen local task inputs

Supply `<TASKS_DIR>/manifest.json` plus one JSONL file per selected task (`mmlu.jsonl`, `gpqa_diamond.jsonl`, `gsm8k.jsonl`, `aime24.jsonl`, `math500.jsonl`). No dataset is fetched implicitly, and benchmark prompts/responses are not shipped in this repository.

```json
{"schema_version":1,"tasks":{"math500":{"dataset_revision":"EXACT_REVISION_OR_EXPLICIT_UNKNOWN","split":"test","prompt_source":"SOURCE_OF_RENDERED_PROMPTS","scorer":"math_verify_final_boxed"}}}
```

Each record is one **already-rendered** request:

```json
{"question_id":0,"repeat":0,"prompt":"COMPLETE_FROZEN_CHAT_PROMPT_ENDING_IN_THINK_PREFIX","gold":"ANSWER","seed":24680}
```

The program does not apply a second chat template. Optional `prompt_hash` must equal SHA256 of the exact UTF-8 prompt. MMLU/GSM8K also require `fewshot_ids` (five IDs) and `fewshot_seed`. MMLU additionally requires `choices:[" A"," B"," C"," D"]`, letter gold and a no-chat prompt ending in `Answer:`. Full input grids must have every question and the exact response indices shown above; GSM8K must vary exemplar seeds per question. Use scorer names from `recipes/reasoning_profiles.json` in the manifest. Missing/unknown revisions must be labeled honestly, not replaced by a guessed commit.

To convert archived response journals without carrying generated answers into the evaluation inputs, copy `configs/reasoning-inputs.example.json`, fill in the source paths and their SHA256 digests, then run `python tools/freeze_reasoning_inputs.py --manifest PATH --output NEW_DIR`. Relative paths are resolved from the input manifest. The exporter verifies source hashes and paired grids, removes response/output fields, and accepts only a complete task grid. It refuses an existing output directory and marks historical paper identity as unestablished. The output contains the ordinary frozen task manifest and JSONL consumed by the runner.

## Configure and execute

Set `PYTHON` to the compatible prepared environment. vLLM generation-only checks do not import the lm-eval vLLM wrapper or require its Ray dependency; MMLU does. Recovered scoring versions are LightEval0.13.0 and math-verify0.9.0. Record/qualify the actual environment; the runner records installed versions and includes them in resume identity.

The observed reasoning Python version is 3.12.13.

The gradientday RTX PRO6000 environment qualified for the BFP8/CT decoding primitives uses vLLM0.18.0, PyTorch2.10.0+cu128 and Transformers4.57.6. MATH scoring uses math-verify0.9.0, latex2sympy2-extended1.11.0 and antlr4-python3-runtime4.13.2. These are a separate environment from the dense/Nano versions in root `requirements.txt`; installing that file into this environment may break compatibility. Full selected tasks also need their scorer packages and, for MMLU, a compatible lm-eval vLLM wrapper and Ray. The worker checks selected scorer APIs before model allocation; primitive qualification alone is not a full-model or full-task validation.

**Use separate scorer environments for the recorded dependency pins.** LightEval 0.13 requires latex2sympy2_extended 1.0.6; math-verify 0.9 requires 1.11.0. The two requirement files in `configs/reasoning-*.requirements.txt` describe these task groups. Select task subsets with a compatible `PYTHON` and separate output directories. This evaluates all five tasks through two runs while retaining each scorer's declared dependency version:

```sh
PYTHON=/envs/reasoning-math/bin/python \
  N4LA_REASONING_TASKS=mmlu,gsm8k,math500 \
  N4LA_REASONING_OUTPUT_DIR=/scratch/reasoning-math \
  bash scripts/reasoning_check.sh full
PYTHON=/envs/reasoning-lighteval/bin/python \
  N4LA_REASONING_TASKS=gpqa_diamond,aime24 \
  N4LA_REASONING_OUTPUT_DIR=/scratch/reasoning-lighteval \
  bash scripts/reasoning_check.sh full
```

Prepare these environments separately from the running evaluation environment. Do not force one latex2sympy version over the other to satisfy an all-task command. Full defaults to all tasks for environments that have independently qualified their complete scorer stack; selecting the two groups above makes the recorded dependency split explicit.

```sh
export PYTHON=/your/environment/bin/python
export CUDA_VISIBLE_DEVICES=0  # An eligible, leased and verified device.
export N4LA_REASONING_MODEL_DIR=/data/models/deepseek32b-nvfp4
export N4LA_REASONING_NVFP4=/data/models/deepseek32b-nvfp4
export N4LA_REASONING_SPR_1_4=/data/checkpoints/deepseek32b/spr-vllm-fused
export N4LA_REASONING_TASKS_DIR=/data/frozen-reasoning
export N4LA_REASONING_OUTPUT_DIR=/scratch/n4la-reasoning
bash scripts/reasoning_check.sh quick --dry-run
bash scripts/reasoning_check.sh quick
```

Alternatively supply `--config PATH` or `N4LA_REASONING_CONFIG` with an allowlisted flat JSON object; environment overrides it. `configs/reasoning.example.json` contains placeholders. Missing required values are prompted only on a terminal; `--non-interactive` fails with the missing setting's name. JSON is never sourced/evaluated as shell code. Protect local configs and place outputs separately from every input tree.

Quick defaults to MATH-500, the first two frozen questions, repeat0 and1024 new tokens. The cap allows the first archived prompt to finish; the second may still stop at the limit. Override with `N4LA_REASONING_TASKS`, `N4LA_REASONING_QUICK_LIMIT`, `N4LA_REASONING_QUICK_TOKENS`, and `N4LA_REASONING_VARIANTS=nvfp4,spr-1:4` (or one variant). The default context is40960; `N4LA_REASONING_CONTEXT`, `N4LA_REASONING_WORKERS` (4) and `N4LA_REASONING_GPU_MEMORY_UTILIZATION` (.92) are explicit options.

Quick still loads the complete 32B weights for each variant and retains decoded BF16 weights plus KV/runtime memory. Reducing questions or output tokens does not reduce weight memory. The qualification host has one 96GB GPU; account for full model I/O when using remote storage. Variants load sequentially. This entry point evaluates supplied exports; the two-model generation workflow covers Qwen3-8B and Nano9B and does not include a 32B SPR generation recipe.

```sh
bash scripts/reasoning_check.sh full --dry-run
bash scripts/reasoning_check.sh full
bash scripts/reasoning_check.sh full --resume
```

Full defaults to all five tasks and ignores quick caps. `N4LA_REASONING_TASKS` may select a subset, reported explicitly. Output is `<OUTPUT>/<quick|full>/`: input/source/environment plan, per-variant `responses.jsonl`, load/runtime audit and completion receipt, plus combined `summary.json`. Each row stores response ID/repeat/seed/gold/prompt hash/token counts/finish reason/scorer output; resumptions require exact input/source/options/environment identity. No prompts are dumped by `--dry-run`. Original models/checkpoints are read-only, and a completed response journal is reused without loading a model again.

Host GPU ownership, leases, CPU/RAM/disk admission and model availability remain caller responsibilities. These scripts do not select an idle GPU, download a model, move another user's job, or relax a resource policy.
