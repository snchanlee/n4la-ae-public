# Code organization

Paths below are relative to the repository root.

The public CLI remains `run.py`. It loads standard-library planning code without importing PyTorch or a backend. The worker entry point remains `worker.py`; each stage gets a separate process to isolate the current and legacy SMS module namespaces.

| Module | Responsibility |
|---|---|
| `n4la_ae/cli.py` | Argument parsing, environment inspection, command dispatch |
| `n4la_ae/suite.py` | Two-model quick/full matrix preflight, execution and summary collection |
| `n4la_ae/suite_config.py` | Allowlisted JSON/environment settings and terminal prompts |
| `n4la_ae/planning.py` | Local input checks and reproducible run plans |
| `n4la_ae/identity.py` | Input discovery and executable source fingerprints |
| `n4la_ae/runner.py` | Output locking, stage processes, verified reuse and run receipts |
| `n4la_ae/common.py` | Shared JSON receipts and contract failures |
| `n4la_ae/worker.py` | CUDA setup, adapter dispatch and completion receipts |
| `n4la_ae/backends.py` | Adapters for SPR, native evaluation and baseline cache workflows |
| `n4la_ae/model_loading.py` | Pinned NVIDIA implementation and native Mamba route checks |
| `n4la_ae/inputs.py` | Frozen calibration and non-mutating checkpoint views |
| `n4la_ae/evaluation.py` | Shared evaluation arguments and per-document accuracy checks |
| `n4la_ae/validation.py` | PPL completeness, load audits and input immutability postconditions |
| `n4la_ae/cache_io.py` | Restricted CPU mmap loading and identity-checked hash memoization |
| `n4la_ae/capture.py` | Full official harness result capture |

`runtime/sms/cli/pruning.py` and `runtime/sms/cli/evaluation.py` retain the backend argument schemas. The backend files keep orchestration and explicit compatibility exports.

| Package | Modules and responsibility |
|---|---|
| `runtime/sms/pruning/` | `runtime_config`: live environment settings; `activation`: Hessian-input quantization; `packed_weights`: layer access/export/permutation; `structure`: constrained code search; `hessian`: block objectives and damping; `refinement`: row/block scale fitting; `assignment`: HOSS assignment and ratio correction |
| `runtime/sms/evaluation/` | `tasks`: task selection/summary; `devices`: placement and runtime defaults; `formats`: activation numeric formats; `hooks`: activation hooks; `smoothing`: SmoothQuant and norm folding; `activation`: quantizer composition; `metadata`: checkpoint queries |

`pruner.py` shrank from 5,315 to 4,002 lines; `evaluator.py` from 3,199 to 1,521. The 47 pruning and 64 evaluation definitions moved without changing their ASTs. Extracted modules import lower-level helpers and never import back into the orchestrators. Calibration-loader patching, Hessian collection, evaluation cache ownership and model/PPL execution remain in their original owning modules. The large `prune_model` and structured search orchestration remain candidates for future decomposition; this change does not claim every backend function is small.

`runtime/external/` and `runtime_legacy/` preserve source layout and provenance. Formatting changes are restricted to the maintained executor, tests, tools and intentionally extracted schemas. Do not apply automatic import or formatting changes across vendor code as a maintenance shortcut.

## Maintenance checks

With Black and Ruff installed in the development environment:

```sh
black --check n4la_ae tests tools run.py worker.py
ruff check .
make lint-backend-modules
python -m unittest discover -s tests -v
```

`pyproject.toml` limits the style checks to maintained code. GPU regression execution is separate from these CPU checks. A source change invalidates existing execution fingerprints and must receive a new validation binding before release; formatting and structural checks alone do not establish new model-accuracy results.

Matrix usage and the complete environment-variable contract are in [EVALUATION.md](EVALUATION.md). Shell entry points retain argument boundaries and never source a settings file. Matrix completion distinguishes quick subsets, full selected subsets and the full 14-case grid.

## Reasoning verification

The Table III path is separate from the two-model matrix: `reasoning_cli.py` builds plans and supervises variants; `reasoning_inputs.py` validates architecture, checkpoint roles and frozen request grids; `reasoning_worker.py` loads a backend only when responses remain. `reasoning_scoring.py` implements task scoring and paired summaries. `reasoning_quant.py` retains the archived BFP8 numerical primitives, while `reasoning_vllm_backend.py` contains the version-specific vLLM integration.

Completed journals retain their SHA receipts; partial journals are regraded before reuse. Selected scorer APIs are checked before model allocation. The recorded LightEval and math-verify dependency pins use separate task-group environments as described in [REASONING.md](REASONING.md). Planning and archive checks allocate no GPU.
