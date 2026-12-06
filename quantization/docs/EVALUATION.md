# Two-model quick checks and complete evaluation

Run from the repository root. These scripts add orchestration around the existing executor; no quantization algorithm is changed. They do not download models, choose an idle GPU, acquire a host lease, or bypass host admission rules.

| Profile | Default coverage | Evaluation scope |
|---|---|---|
| `quickcheck.sh` | Qwen3-8B and Nano9B, each NVFP4 and SPR-1:4: 4 cases | Wiki/C4 one window each; accuracy off |
| `evaluate_all.sh` | Both models, each NVFP4, M2XFP, MSQ-A8 and SPR-1:2/4/8/16: 14 cases | Complete Wiki/C4 windows and all six official accuracy tasks |

Quick checks verify loading and execution only. Their PPL/accuracy values are not comparable to the paper's full evaluations. Full evaluation completes the selected experiment; it does not automatically certify agreement with the paper.

## Configure once

Activate your environment, or set `PYTHON` to its Python executable. Missing required settings are requested once when stdin is a terminal. Noninteractive runs fail with the missing setting's name.

```sh
export PYTHON=python3
bash scripts/configure.sh --profile quick --save-config results/evaluation-config.json
export N4LA_CONFIG="$PWD/results/evaluation-config.json"
bash scripts/quickcheck.sh --dry-run
bash scripts/quickcheck.sh
```

The configuration command validates paths but does not allocate a GPU. Actual execution requires `CUDA_VISIBLE_DEVICES` to name exactly one eligible index or UUID. Obtain the host's normal allocation/lease before execution. The example index in `configs/` is a placeholder, not a device reservation.

Settings can come from exported environment variables or a flat JSON file. Environment values override JSON. JSON is parsed as data, never sourced as shell code; use real paths or `~`, not shell expressions such as `$MODEL_ROOT`. Configuration files created by `--save-config` have mode 0600 and are not overwritten. Save local settings under ignored `results/` and keep them out of a public release. Tokens and unrelated environment variables are not requested or saved.

`configs/quick.example.json` and `configs/evaluation.example.json` list portable placeholders. Edit a copy, or answer the interactive prompts. Defaults for quick methods/ratios are not persisted automatically, so a saved quick configuration can later collect the additional full-evaluation paths.

## Required settings

| Variable | Meaning |
|---|---|
| `PYTHON` | Python executable used by shell wrappers; activate an environment or export this separately |
| `N4LA_CONFIG` | Optional JSON configuration path |
| `CUDA_VISIBLE_DEVICES` | One eligible GPU index/UUID; actual runs only |
| `N4LA_TEXTS_DIR` | Frozen Wiki and C4 input directory described in the root README |
| `N4LA_OUTPUT_DIR` | Output root; must not overlap input model/checkpoint/text directories |
| `N4LA_QWEN_MODEL_DIR`, `N4LA_NANO_MODEL_DIR` | Local model config/tokenizer snapshots for native NVFP4/SPR loading |
| `N4LA_QWEN_NVFP4`, `N4LA_NANO_NVFP4` | Original packed NVFP4 checkpoint directories, also used as SPR generation sources |
| `N4LA_QWEN_SPR_1_4`, `N4LA_NANO_SPR_1_4` | Existing packed SPR-1:4 checkpoints for the default quick check |

For full evaluation with existing checkpoints, add these for each prefix `QWEN` and `NANO`:

- `N4LA_<PREFIX>_SPR_1_2`, `_SPR_1_8`, `_SPR_1_16`.
- `N4LA_<PREFIX>_DENSE_MODEL_DIR`: original dense BF16 snapshot. M2XFP/MSQ-A8 require this even when loading a saved quantization cache; it must not be an NVFP4 model.
- `N4LA_<PREFIX>_M2XFP_CACHE`, `N4LA_<PREFIX>_MSQA8_CACHE`: saved `.pt` cache files.

Use the exact packed checkpoint directory containing its metadata/weights, not a parent directory holding multiple variants. Nano uses the pinned NVIDIA remote model implementation and native dependencies documented in the root README. The full accuracy suite also needs its local harness datasets/resources, or explicit `N4LA_ALLOW_NETWORK=1`. No implicit model download is added.

## Full evaluation

```sh
bash scripts/evaluate_all.sh --config results/evaluation-config.json --dry-run
bash scripts/evaluate_all.sh --config results/evaluation-config.json
# Resume matching inputs/options/source only:
bash scripts/evaluate_all.sh --config results/evaluation-config.json --resume
```

All selected cases are preflighted before a case starts. The full profile adds no PPL or accuracy caps and always requests all six tasks. It ignores quick-only cap settings. Missing later-case inputs therefore fail before launching an earlier case.

Quick and full runs have separate output namespaces. Successful stages are reused only through the canonical executor's input/source/output checks. Stop on a failed case, inspect its log, and resume the unchanged suite after resolving the cause; do not edit the scientific recipe in place and expect old results to be reused.

## Generate checkpoints before evaluating

Generation is explicit:

```sh
bash scripts/evaluate_all.sh --config results/evaluation-config.json --generate --dry-run
bash scripts/evaluate_all.sh --config results/evaluation-config.json --generate
```

Supply both original packed NVFP4 sources, both dense BF16 models, `N4LA_CALIBRATION_JSONL` for PG19/FineWeb, and `N4LA_NANO_MIXED_CALIBRATION_JSONL` for the legacy Nano SPR-1:8 recipe. Existing SPR/cache paths are not required for generated cases. Calibration recipes are in `recipes/`.

Generated weights are controlled regenerations, not recovery of historical paper checkpoints. `--generate` can take substantially longer than evaluation. Even in the quick profile it retains the complete quantization recipe; quick caps shorten evaluation only. Default quick verification uses existing checkpoints.

## Options and results

- `N4LA_WORKERS=4`, `N4LA_BATCH_SIZE=4`: bounded CPU threads and maximum evaluation batch size.
- `N4LA_QUICK_ACCURACY=1`, `N4LA_QUICK_ACC_LIMIT=32`: optional small six-task quick accuracy check; still a subset.
- `N4LA_QUICK_PPL_WINDOWS=1`: quick PPL window cap.
- `N4LA_MODELS=qwen3-8b,nano9b`, `N4LA_METHODS=nvfp4,m2xfp,msq-a8,spr`, `N4LA_RATIOS=1:2,1:4,1:8,1:16`: optional selections. Full-profile defaults cover all 14; a selected subset is labeled separately.
- `N4LA_ALLOW_NETWORK=1`, `N4LA_EAGER_CACHE=1`, `N4LA_NO_HASH_MEMO=1`: explicit backend networking or cache behavior.
- `--non-interactive`: never prompt. `--dry-run`/`--plan`: validate and print commands without model loading.

Outputs are under `<N4LA_OUTPUT_DIR>/<quick|full>/<checkpoints|generate>/`: `suite_plan.json`, `summary.csv`, `summary.json`, successful `suite_complete.json`, and per-case `jobs/` logs, plans, metrics and completion receipts. Full summaries include paper values and measured deltas without declaring a fixed acceptance tolerance. Quick summaries omit numerical paper deltas because window/subset caps change the experiment.

The scripts have CPU/synthetic orchestration regression coverage. Availability of the full workflow is separate from evidence that all 14 real model runs have been executed on the current source; consult the packaged validation receipt for actual execution coverage.
