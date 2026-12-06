# Llama-3.3-70B extension

The direct CLI supports `llama3.3-70b` with the original NVIDIA NVFP4 baseline
and newly generated SPR 1:4. This is an extension experiment: the paper's
quantization tables did not evaluate this model. Use the direct CLI for this extension.

Original source: `nvidia/Llama-3.3-70B-Instruct-NVFP4`, immutable revision
`f792b707002f2c613e0729c6b37bbcedc4efa94e`. The preflight pins config, tokenizer,
quantization metadata and shard index hashes, checks all nine shard sizes and
bounded safetensors headers, and requires all 560 expected packed projection
triplets. The GPU worker compares all nine payload SHA256 values with NVIDIA's
fixed LFS hashes, reusing the runner's verified hash memo. A same-shaped model
with different weight bytes is rejected. The loader requires the built-in
`LlamaForCausalLM` implementation, 80 layers and the registered dimensions;
remote custom model code is disabled.

After staging the pinned original and frozen calibration/evaluation inputs:

```sh
# Optional native low-host storage. Use a private, writable sample directory.
export SMS_LOW_HOST_MEMORY=1
export SMS_SAMPLE_BANK_DIR=/path/to/private-work/samples
export NVFP4_PIN=0
export SMS_FADVISE_DONTNEED=1

python run.py plan --model llama3.3-70b --method nvfp4 --phase evaluate \
  --model-dir /path/to/pinned-snapshot --texts /path/to/frozen-texts \
  --output /path/to/new-baseline --ppl-windows 1 --skip-accuracy

python run.py run --model llama3.3-70b --method spr --phase all --ratio 1:4 \
  --model-dir /path/to/pinned-snapshot --calibration /path/to/calibration.jsonl \
  --texts /path/to/frozen-texts --output /path/to/new-spr \
  --ppl-windows 1 --skip-accuracy
```

The SPR generation recipe applies the unchanged Qwen3-8B full SPR1:4 HOSS/SCR
arguments to this architecture, including seed1234, 128 Hessian chunks and
24 SCR passes. It is not a recovered historical Llama70 recipe. A one-window
evaluation limit does not shorten pruning. Only SPR1:4 is registered for this
extension; other SPR ratios and M2XFP/MSQ methods fail before execution.

For all-window PPL of an existing generated checkpoint, select
`--method spr --phase evaluate --checkpoint /path/to/generated-checkpoint` and
omit `--ppl-windows`. Use a fresh output path for a changed protocol. `--resume`
requires the same source/options/input identity. Frozen C4 evaluation covers
the registered 2048 validation documents, and the Wiki input covers the frozen
test texts. Accuracy tasks run only when requested by omitting `--skip-accuracy`.

Use the existing host admission and shared GPU lease controls before running.
The checkpoint is approximately43 GB; actual CPU/GPU peaks depend on loader,
pruning and save phases. This profile does not waive resource gates or establish
that a specific host fits the entire flow. Evaluation uses the package's BFP8
activation/decoded-weight accuracy path; it is not a benchmark of NVIDIA's
native A4 execution engine or an accelerator performance claim.

`SMS_LOW_HOST_MEMORY=1` enables file-cache retirement of just-read ranges during
SHA256 hashing (64 MiB intervals plus the tail). Digest computation, file-change
checks and trusted memo invalidation remain active. This flag does not by itself
establish a complete-flow memory bound; loading, pruning and serialization must
also fit the admitted budget. It never modifies checkpoint bytes.

The same opt-in enables per-shard GPU loading, file-specific cache retirement,
bounded native checkpoint export and exact FP32 sample storage under
`SMS_SAMPLE_BANK_DIR`. The sample store preserves values, selection order and
live Tensor aliases. Native low-host pruning requires structured native pruning;
the registered SPR recipe supplies those flags. Checkpoint shards target 1 GiB;
a larger individual tensor is written alone. CPU offload and full-source CPU
pinning are rejected. These storage options preserve the numerical recipe and
are disabled for default runs. Actual full-flow memory must still be measured.
