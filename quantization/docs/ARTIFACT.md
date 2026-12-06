# Artifact scope and validation

## Supported paths

The runner exposes NVFP4 evaluation, SPR structured-pruning generation/evaluation, and M2XFP and MicroScopiQ A8 cache generation/evaluation for Qwen3-8B and Nano-9B. Inputs must be staged locally as described in the [setup guide](../../docs/SETUP.md); the program does not resolve or download assets implicitly. Nano custom code uses the pinned NVIDIA revision and source guard described by the recipe/runtime.

The current comparison record contains fourteen full model/method evaluations from the prior verification workspace. Those are reference evidence and do not mean this packaged runner has freshly reproduced all fourteen. The Nano SPR 1:8 recipe is a controlled regeneration from an identified older source revision and mixed calibration recipe; it is not recovery of the historical checkpoint or proof of identical historical identity. The other Nano SPR ratios are controlled regenerations as well. See `recipes/profiles.json` and `reference/` for exact source/revision and comparison results.

## I/O and execution safeguards

Baseline caches may use CPU memory mapping with `weights_only=True`; mapping is private copy-on-write and avoids eagerly materializing the entire tensor payload. Eager loading is available with `--eager-cache`. Hash memoization can reduce repeated hashing of unchanged local files; its metadata receipt is a performance aid, not cryptographic proof. Full SHA-256 values remain in run receipts for files actually hashed.

Stages run in separate worker processes and emit completion receipts after checks. Resume requires matching plan, source fingerprint, and input fingerprints. Give each run its own output directory and retain it for resume. The executor requires Python assertions to remain enabled. It does not itself reserve a GPU; launch it under the host's approved job/lease procedure.


## Matrix evaluation workflow

The two-model quick and full-matrix scripts in `scripts/` orchestrate the existing executor. See [EVALUATION.md](EVALUATION.md). Full evaluation has no PPL/accuracy limits; explicit generation retains the scientific recipes.

## Reasoning workflow

`scripts/reasoning_check.sh` targets Table III's DeepSeek-R1-Distill-Qwen-32B NVFP4/SPR1:4 pair. [REASONING.md](REASONING.md) describes the task protocols, frozen input exporter and separate scorer environments.
