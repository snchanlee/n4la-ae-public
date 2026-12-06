# Six-model quality and reasoning runner

Run `python reproduce.py` or `./scripts/reproduce.sh`. The interactive
setup asks for the profile, scope, original/data cache, private work directory,
prepared Python environments.
Models, inputs, environment installation and experiment stages are recorded in
the work directory. Originals and public datasets use the Hugging Face cache;
generated checkpoints, environments and logs use the private work directory.

The shell launcher also works from outside the repository. Set `PYTHON` to
choose its interpreter. For example:

```sh
./scripts/reproduce.sh check --hf-home /scratch/hf --work-dir /scratch/ae
./scripts/reproduce.sh env --work-dir /scratch/ae --base-python /usr/bin/python3.11
./scripts/reproduce.sh prepare --work-dir /scratch/ae --hf-home /scratch/hf
./scripts/reproduce.sh quick --work-dir /scratch/ae --hf-home /scratch/hf --resume
./scripts/reproduce.sh full --config configs/my-paper.json
```

`check` reports Python prerequisites, NVIDIA GPU inventory, CUDA compiler
availability and disk space without installing anything or opening a CUDA
context. `env` installs or checks the private Python environment. `prepare`
also downloads and freezes inputs. Resume with the same configuration. You can
add the host GPU indices at execution time if preparation
left them unset. The default is the Hugging Face cache under
`XDG_CACHE_HOME` or `~/.cache`. `--hf-home` and `HF_HOME` override it.
For an offline run, supply verified model and input paths in the config and
use `--offline`. Python package installation has its own pip configuration.
If the network has trouble with Xet transfers, try
`HF_HUB_DISABLE_XET=1 ./scripts/reproduce.sh prepare` with the same inputs.
Hugging Face still downloads the pinned revision and the runner verifies its
hashes.

The six quality models are:

- `qwen3-8b`
- `qwen3.6-35b-a3b` (the actual paper model; no Qwen3.5 substitution)
- `qwen3.5-122b-a10b`
- `nano9b`
- `nemotron3-nano-30b-a3b`
- `nemotron3-super-120b-a12b`

The paired default methods are original NVIDIA NVFP4 and **our-pruner-generated
SPR1:4**. The integrated runner does not download SPR weights or adopt arbitrary
pre-pruned checkpoints. Other SPR ratios and the legacy two-model external
baseline suite remain separate workflows.

Each quality case computes WikiText/C4 perplexity and the unweighted six-task
average of ARC-Easy, ARC-Challenge, HellaSwag, WinoGrande, PIQA and BoolQ.
Full accuracy requires all official document IDs and raw scored samples; an
empty task or a zero placeholder cannot pass as a completed average. PPL full
coverage is calculated from the actual tokenizer and frozen texts. C4 refers to
the frozen first2048 validation documents, not the entire C4 corpus.

The reasoning model is DeepSeek-R1-Distill-Qwen-32B, with paired NVFP4/newSPR1:4
evaluation on MMLU, GPQA-Diamond, GSM8K, AIME2024 and MATH500. The registered
full profiles retain their task-specific protocols and repeats. Math and
LightEval scorers use separate environments. Generation is performed by our
pruner before candidate evaluation. The vLLM path is BFP8 Q/DQ + BF16 GEMM
accuracy emulation; it makes no nativeA4 or accelerator-throughput claim.

## Quick and full

Quick runs one WikiText and one C4 window per selected model. Its default is
Qwen3-8B NVFP4. Select Qwen3-8B, Nano-9B-v2, or both, and optionally select SPR1:4
to exercise the full pruning recipe before PPL. Quick skips AvgAcc and reasoning.
It prepares the source model and frozen texts from the selected HF cache, and
only requests calibration for SPR. Quick results are execution checks.

Full removes quality caps and requires full task document coverage. Reasoning
uses the registered full question/repeat grids and32768 generation-token budget
(MMLU uses its separate likelihood protocol). Full refuses quick question caps
or short generation budgets. A user-selected task/model subset remains labeled
as that subset. No result is imported from paper reference tables.

```sh
# Read-only plan: no Torch import, GPU allocation, download or directory creation.
python reproduce.py --profile full --scope all --models all --plan

# Interactive preparation and quick execution.
python reproduce.py

# Small-model PPL including cache and environment preparation.
python reproduce.py --profile quick --models qwen3-8b \
  --hf-home "$HF_HOME" --work-dir /path/to/private-work \
  --gpus 0

# Configured execution / preparation / resume.
python reproduce.py --config configs/my-paper.json --non-interactive
python reproduce.py --config configs/my-paper.json --prepare-only --non-interactive
python reproduce.py --config configs/my-paper.json --resume --non-interactive
```

Start with `configs/paper.example.json`, supplying the host's authorized GPU
indices/UUIDs. `N4LA_PAPER_CONFIG`,
`N4LA_PAPER_WORK_DIR`, `N4LA_PAPER_GPUS`, `N4LA_PAPER_LEASE_DIR`,
`N4LA_PAPER_QUALITY_PYTHON`, `N4LA_PAPER_REASONING_PYTHON` and `HF_HOME` can
set the corresponding values. Keep HF authentication in the normal environment
or HF credential store; do not place tokens in the JSON configuration.

Prepared quality Python can be supplied with `quality_python`. Reasoning can
provide `reasoning.python.math` and `reasoning.python.lighteval`; otherwise
`setup_environment=true` installs isolated environments after checks. CUDA
compiler/toolkit compatibility is required for native Mamba/conv builds.
Failures preserve logs and stop the run. Supplied environments are probed and
fingerprinted; their global/base packages are not modified.

## Original identity and local inputs

Default HF repositories/revisions are pinned in `recipes/paper_sources.json`.
`recipes/paper_identity.json` binds canonical config, tokenizer, remote code and
original weight hashes. The guard also applies to supplied local model paths.
The two previously verified large-model native original exports have registered
raw-byte bindings. Unregistered native exports require a separately verified
identity definition; relabeling an arbitrary model is rejected.

Optional `model_inputs[model]` fields are `model_dir`, `checkpoint`, `calibration`
and `texts`. Defaults download missing official originals and freeze public
evaluation/calibration inputs. Set both `allow_download=false` and
`allow_network=false` for a fully prepared offline run. Nano9B's external NVIDIA
model implementation is separately pinned to its qualified dense-code revision;
offline preparation must contain that code too.

GPQA may require HF access approval. A prepared response-free input directory can
be supplied with `reasoning.tasks_dir`. For a single supplied task, use
`reasoning.task_inputs`, for example
`{"gpqa_diamond":"/path/to/verified/frozen-inputs"}`. The exporter
`tools/freeze_reasoning_inputs.py` can verify paired owner-held journals and
remove responses. Provided prompts, seeds, gold labels, provenance and file
hashes are checked; supplied-task inputs are merged with newly prepared public
tasks. Their historical paper identity is not inferred.

For GSM8K, the freezer also accepts `"source_format": "archived_gsm8k"`
in its input manifest with `"task": "gsm8k"`. Supply the five verified
journals for each method in `sources` and `paired_sources`, with a SHA256
per file. The freezer preserves the exact rendered five-shot turns, targets
and seeds, and exports only the 6,595 requests and provenance. Set
`reasoning.task_inputs.gsm8k` to the exported directory, or use the
`{"path": "...", "sha256": "..."}` form to pin its request file. This
substitutes the inputs only. Replaying the historical score also requires the
archived vLLM and lm-eval generation and scoring conditions.

## Resources, outputs and validation scope

Quality evaluation defaults to `batch_size: "auto"`. The worker reads
free VRAM on each visible GPU and uses the smallest value to choose a probe
ceiling. The PPL and lm-eval backends then probe the loaded model for a batch
that fits. The worker records the GPUs, free VRAM and ceilings in
`evaluate/batch_policy.json`; probe results are in the stage log. Use
`--batch-size 4` or a positive integer in the JSON to set a fixed ceiling.
The GPU must still support the selected model, native kernels and device count.
Reasoning retains its registered serial request scheduler because changing
generation cohorts can change sampled responses.

Cases execute in sequence. Downloads check the remaining model bytes on the Hub
cache volume. The generation plan estimates working space from checkpoint size
and reports when the estimate exceeds available space. An explicit `disk_gib`
setting requires that much free space at the start of a stage. Completed outputs
stay on disk, so a full run needs space for the retained artifacts.

Generation and evaluation are separate subprocesses. Large122B/120B
quality evaluation requires two visible GPUs; their generation requires one.
Other registered quality phases and reasoning phases use one. The coordinator
checks the selected devices for active compute processes before each stage.
Obtain GPUs through the host's allocation procedure before launching a GPU job.

The runner checks available bytes on the work volume. The runner checks the active compute-process inventory. Linux
and the container scheduler manage CPU time and memory. Set
`host_memory_gib` to supervise an explicit RAM budget and record samples
in `memory.jsonl`. Use
`stage_timeout_seconds` to set a wall-clock limit for each phase.

`paper_state.json` records active/failed/completed cases, `resolved_config.json`
records prepared paths, and `summary.json`/`summary.csv` contain validated results.
Per-case folders include stage plans, logs, memory/lease receipts, raw accuracy
captures and generated weights. Resume requires identical source/configuration,
input bytes, environment identity and unchanged completed outputs. Failed
attempts remain separate. Reusing a prior score does not constitute new inference.


CPU planning/tests, limited GPU checks and full-paper evaluations are separate
evidence classes. Newly pinned metadata and controlled inputs do not prove exact
identity with the original paper run. Inspect the validation receipt before
describing the integrated six-model/full-reasoning matrix as reproduced.
