# Environment setup

Run the commands from the repository root after cloning or extracting the ZIP.
Use the CPU path for Figures 8 and 10, and the GPU path for quantization,
perplexity, accuracy, and reasoning. The two paths can run independently.

## Check this machine first

```sh
./run.sh --check
./run.sh --check --json
```

The setup entry point accepts the same command as `./setup.sh --check`. Run the check inside the shell or container intended for the experiment. Set `HF_HOME` to the cache you will use and optionally pass `--work-dir /path/to/new-run` to assess its filesystem. The check reads local inventory and shard sizes. It installs no packages, starts no CUDA context and writes no results.

**Ready** identifies offline CPU experiments. **Candidate** identifies an idle GPU configuration of the tested B200 class. The runner still qualifies the environment, validates inputs and acquires the assigned GPUs when you confirm the run. **Probe first** identifies another GPU or an unconfirmed driver/runtime. Start with Quick there. **Prepare**, **need GPU**, or a storage diagnosis identifies the first prerequisite to address. The missing-shard estimate covers original weights. Environments, datasets, temporary files and SPR exports use additional space. GPQA access and numerical agreement are checked during the actual workflow. To start the suggested experiment, run `./run.sh` and accept the highlighted recommendation.

## CPU only

Use Linux and Python 3.10 or newer. The numerical checks use the standard
library and the inputs included in the bundle.

```sh
python3 --version
python3 simulator/tools/reproduce_hardware.py all \
  --output results/hardware --workers 6
```

Use a new output directory on each run. Optional plots require Python
3.10–3.12 and a plotting environment:

```sh
python3.11 -m venv results/figures-venv
results/figures-venv/bin/python -m pip install -r simulator/requirements-figures.txt
results/figures-venv/bin/python simulator/tools/reproduce_hardware.py all \
  --output results/hardware-plots --workers 6 --plot
```

## GPU prerequisites

| Item | What to prepare |
|---|---|
| Python | Linux and Python 3.11 with working `venv`, `ensurepip` and `sqlite3`. The launcher uses its own isolated environments or a qualified interpreter you supply. |
| GPU and driver | An authorized NVIDIA GPU and a driver compatible with your PyTorch build. The default Linux PyTorch wheel uses CUDA 13.0 and needs a driver from the R580 series or newer. The reference Quick run used one NVIDIA B200. |
| C compiler | Quick uses Triton, which builds a host-side helper on its first GPU run. Install GCC or Clang and the C development headers. |
| CUDA toolkit | For Nemotron/Mamba native builds, have a toolkit compatible with PyTorch, `nvcc` and a compatible C++ compiler. The runner installs Python packages in the private environment. Install the system driver and toolkit through your host's supported procedure. |
| Network | Access to the configured Python package index and Hugging Face. The first vLLM run may also fetch FlashInfer kernels from NVIDIA. Request access to any gated assets required by the selected profile, including GPQA if applicable. |
| Storage | Separate paths for the Hugging Face cache and generated checkpoints, environments and logs. For cold Quick, the recorded setup had about 30 GiB of disk headroom and a host with about 96 GiB of RAM. The six original full-quality checkpoints alone total about 206 GiB. |
| Allocation | Quick uses one GPU. Full Qwen3.5-122B-A10B and Nemotron-3-Super-120B-A12B evaluation use two. Follow the host's allocation procedure and use its GPU UUID lock directory on a shared machine. |

Run these checks on the machine that will execute the experiment:

```sh
python3.11 --version
python3.11 -c 'import ensurepip, sqlite3, venv; print("Python setup modules available")'
nvidia-smi -L
nvidia-smi
cc --version
```

If the Python check fails, install or load a Python 3.11 distribution with
those modules. For native builds, verify your selected toolkit:

```sh
# Set this only if the correct toolkit is outside your current PATH.
export CUDA_HOME=/path/to/cuda-toolkit
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
c++ --version
```

`nvidia-smi` checks the driver and GPU. `nvcc --version` checks the toolkit
compiler. The installed CUDA-enabled Torch wheel must also suit the device.

## NVIDIA GPU compatibility

Start with **Quick** on one assigned GPU. The quality evaluator unpacks
the NVFP4 weights for BF16 evaluation. The B200 reference
is also the source of the runtime estimates. Use `./run.sh --check` on the
execution host, then select **Quick** in `./run.sh`.

For an Ampere or Ada workstation using an older CUDA 12 driver, such as
R535 on an RTX 3090 or RTX 4090, use the native Python launcher and select
the CUDA 12.6 build of the same pinned PyTorch release:

```sh
export N4LA_PAPER_QUALITY_CUDA=cu126
./setup.sh --check
./run.sh
```

The launcher qualifies a supplied Python or prepares a private CUDA 12.6
quality environment automatically. Keep the variable set to resume a run
using this environment. The standalone quality runner also accepts
`--quality-cuda cu126`. An RTX PRO 6000 Blackwell with a CUDA 13 compatible
driver can use the default environment. Treat a completed Quick run as a
qualification for the two single-window PPL checks before attempting larger
experiments. Table III installs separate reasoning environments.

The native compatibility check completed Qwen3-8B NVFP4 Quick and SPR-1:4 generation followed by the same Quick evaluation on one RTX 3090, RTX 4090, and RTX PRO 6000 Blackwell each. These runs checked execution of the two PPL windows. RTX 4090 NVFP4 Quick used the auto-installed PyTorch 2.13.0 CUDA 12.6 environment. Its SPR run used a separately supplied PyTorch 2.11.0 CUDA 12.6 environment. Both RTX 3090 checks used PyTorch 2.13.0 CUDA 12.6. Both RTX PRO 6000 Blackwell checks used PyTorch 2.13.0 CUDA 13.0. Use the B200 reference configuration for the larger Table I and Table III workloads.

## Docker image

From the extracted `n4la-ae/` directory, load the Linux/amd64 image archive downloaded alongside the ZIP:

```sh
zstd -dc ../n4la-ae-hpca2027.tar.zst | docker load
./docker-run.sh --review
```

Alternatively, build from this directory with `docker build --platform linux/amd64 -t n4la-ae:hpca2027 .`. CPU figures run offline. The image includes Python 3.11, Quick’s CUDA PyTorch environment, GCC, G++, Ninja, CUDA 13.0 NVCC and development headers for native extensions. Other experiment environments install on demand. GPU use requires Docker Engine with NVIDIA Container Toolkit configured, a compatible NVIDIA driver (R580 series or newer for the supplied wheels), and access to model, dataset and package downloads for a first run.

```sh
# Dedicated host with GPU 0 assigned.
./docker-run.sh --gpus 0 --check
./docker-run.sh --gpus 0
```

Select Quick or Custom and accept the displayed mount paths. Use `--gpus 0,1` for the two-GPU experiments. To prepare inputs first, append `--setup` to the GPU command. The wrapper resolves host indices to UUIDs and provides 8 GiB of shared memory to multi-process workers. For a gated dataset, use the hidden token prompt, a saved token in the cache, or set `HF_TOKEN_PATH` to a readable host token file. The wrapper mounts that file read-only.

Host output defaults to `$PWD/results` (override with `N4LA_RESULTS`). The host cache follows `HF_HOME`, then the XDG or home cache. These paths map to `/artifact/results` and `/hf` inside the container. Pick a run subdirectory under `/artifact/results` so checkpoints, environments, reports and logs survive container exit. A run printed as `/artifact/results/my-run` can be reopened with `./docker-run.sh --show /artifact/results/my-run`. To replay a recorded backend command, use the original GPU options followed by `--`, then the command from `run.json` with `--resume` appended.

## Guided environment setup

```sh
./setup.sh
```

Choose **Check host and Python**, **Prepare Python environments**, or **Prepare
Python, models and inputs**. The preparation actions ask which profile and,
for Table I, which models and methods to prepare. The wizard does not acquire
GPU leases, prune checkpoints or run evaluation.

Before proposing an install, the wizard checks the active virtualenv or
Conda environment, registered Conda environments, the checkout's `.venv`
and previous setup paths. It reads installed package versions without
importing CUDA. Matching Python 3.11 environments appear as reuse choices
for the selected workflow. The backend then checks the selected interpreter
with real imports. The wizard can install private environments for quality,
math, LightEval and the matched GSM8K replay.

The wizard saves a `setup.json` and `setup.log` under the selected output
directory. After successful preparation it records reusable paths under
`results/latest-setup.json`. The run menu suggests that cache and can reuse
the prepared Python environments when they pass the selected profile's
checks. The setup report lists the detected and selected paths. Existing
exported settings take precedence.

## Interactive runner

Run `./run.sh` from the artifact root. The script locates an installed Python
and opens the full-screen menu. Use arrows to move, Space to toggle multiple
selections, and Enter to proceed. Scroll through the plan and results using
the arrow keys or Page Up and Page Down. During execution, Esc or Ctrl+C
stops the active job and saves the report. Use `./run.sh --plain` for line
prompts. Piped input also uses line prompts.
Choose **Quick** for Qwen3-8B NVFP4 PPL or **Custom** for selected paper
results. The Table I menu lets you choose both the checkpoints and NVFP4
or SPR-1:4. The Table III menu offers a check of the first two questions per task and
a full accuracy run. Both use the matched GSM8K prompt grid.

Before launch, the runner adds the selected stage times, including SPR pruning,
then rounds the sequential wall-clock estimate to hours. Sub-hour estimates appear
as `<1 h`. GPU estimates use the B200 validation
host and exclude environment installation, downloads and allocation waits.
Table III uses the recorded batched timing as a baseline for the serial
stages. The recorded Quick run from an empty HF cache finished within an hour
with a prepared Python environment.

GPU selections show the detected devices and ask you to select the ones
assigned to you.
The menu also asks for the cache and run output paths. The backend automatically
prepares missing original models and datasets at their registered revisions
and checks their identity. Complete any gated-model or dataset access setup
before launching a profile that needs it. The menu accepts a Hugging Face token
without echoing or saving it in the report. Table III checks the registered
GSM8K package versions and installs them in a private environment when
needed.

```sh
./run.sh --plan
./run.sh --show /path/to/run-directory
```

Choose **View previous results** from `./run.sh` to reopen a report. The output
directory contains `run.json`, one log per selected job, and
the native per-job files. The report records commands, estimates, elapsed
times, stage status, published metrics, and paths to generated data.
It is updated during execution and when a run exits. On interruption,
finished stages remain available and pending stages keep their status.
The report links to in-progress reasoning journals when available, while
accuracy rows come from completed scorer outputs.

## Quick from a clean environment

Replace GPU 0 below with the index or UUID assigned to you.

```sh
export PYTHON="$(command -v python3.11)"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export N4LA_PAPER_WORK_DIR="$HOME/n4la-work/quick-qwen3-8b"
export N4LA_PAPER_GPUS=0


```

Set `HF_HOME=/data/huggingface` instead when using an approved shared cache at
that path. The runner uses `hub/`, `datasets/`, and other cache subdirectories
under this root. Work directories hold private generated assets. Keep any
HF access token in your normal credential store or in `HF_TOKEN` for the
current shell. The JSON configuration holds paths and choices.

Run the stages in order:

```sh
# 1. Inspect the host, paths, free space, GPU inventory and Python modules.
./quantization/scripts/reproduce.sh check --config configs/quick.json

# 2. Create or qualify a private Python environment.
./quantization/scripts/reproduce.sh env --config configs/quick.json \
  --base-python "$PYTHON" --non-interactive

# 3. Fetch and verify the registered original model and freeze evaluation inputs.
./quantization/scripts/reproduce.sh prepare --config configs/quick.json \
  --base-python "$PYTHON" --non-interactive

# 4. Continue the prepared run on the selected GPU.
./quantization/scripts/reproduce.sh quick --config configs/quick.json \
  --base-python "$PYTHON" --non-interactive --resume
```

`check` reports readiness information without installing packages.
`env` and `prepare` run without allocating a GPU. The first `prepare` writes
a run state, so step 4 uses `--resume` with the same paths and configuration.
When starting from a fresh work directory, you can run step 4 without
`--resume` to perform setup, input preparation and evaluation in one command.
Omit `--non-interactive` and any values you want the launcher to ask for.

For Quick, the GPU stage runs one WikiText-2 window and one C4 window with the
registered Qwen3-8B NVFP4 checkpoint. The recorded B200 values were **7.6611**
and **16.1418**. Use `summary.json` or `summary.csv` for completion and scores.

| Where to look under the work directory | Contents |
|---|---|
| `envs/paper-quality/` | Auto-created quality environment, when needed |
| `preparation/install-quality.log` | Installation log when the runner creates an environment |
| `preparation/runtime-quality.json` | Torch and SQLite runtime compatibility probe |
| `paper_state.json` and `resolved_config.json` | State, environment and pinned input paths |
| `runs/` | Per-model logs, validated metrics and generated checkpoints where applicable |

## Full evaluation and existing environments

Use a separate work directory for each profile or model selection. For
the full quality matrix, use two authorized devices and the registered
batch ceiling of four:

```sh
export N4LA_PAPER_WORK_DIR="$HOME/n4la-work/full-quality"
export N4LA_PAPER_GPUS=0,1
./quantization/scripts/reproduce.sh full --scope quality --models all \
  --batch-size 4 --base-python "$PYTHON" --non-interactive
# Optional: supply a separate paper-comparison CSV.
python3 tools/compare_quality.py --reference /path/to/paper_comparison.csv --require-all "$N4LA_PAPER_WORK_DIR/summary.json"
```

A single-model full run can use `--models qwen3-8b` and one authorized GPU.
Use a fresh work directory when changing the model, method or profile.
The standard quality environment uses the packages pinned in
[`quantization/requirements.txt`](../quantization/requirements.txt).
Use `--quality-python /path/to/venv/bin/python` to qualify a prepared
environment on a host with its own CUDA wheel distribution. Select the
virtual environment's `bin/python` itself. The launcher probes the supplied
interpreter before using it. Set `setup_environment: false` in the
configuration if qualification failure should stop the run without attempting
to create a private environment.

For all five Table III tasks, use the top-level reasoning launcher with two
authorized devices and Python 3.11. The launcher prepares the matched GSM8K,
math and LightEval environments. All five tasks reuse the same pruner-generated export.

```sh
python3.11 tools/run_paper_reasoning.py --plan
python3.11 tools/run_paper_reasoning.py \
  --work-dir "$HOME/n4la-work/paper-reasoning" --gpus 0,1
```

To qualify and reuse a specific matched environment, use
`--gsm-python /path/to/venv/bin/python` or set `N4LA_PAPER_GSM8K_PYTHON`.
Use `./setup.sh` to prepare the Table III environments before GPU allocation.
The launcher also accepts `--hf-home` and `--lease-dir`, or inherits
`HF_HOME` and `N4LA_PAPER_LEASE_DIR`. Use `--resume` with the same
interpreter and settings to reuse completed cases. An interrupted controlled reasoning case restarts with pruning and the four controlled tasks. An interrupted GSM8K variant starts a new whole-variant attempt. Keep the final `summary.json` and the per-stage
logs.

## Recover an interrupted guided run

Open the saved run with `./run.sh --show /path/to/run-directory`. For
Quick, Table I, or Table III, find the interrupted job's original backend
command in its `command` array in `run.json`.
Run that command from the extracted artifact root with `--resume` appended.
Keep the original job work directory, cache, interpreters and GPU allocation. For Docker, make the same HF token available through `HF_TOKEN` or `HF_TOKEN_PATH` if gated data still need access. The launcher reuses completed cases and writes a new attempt for the interrupted case. An interrupted SPR case repeats pruning. Keep old attempts until you have copied any logs you need.
Check that job's `summary.json` after recovery. The top-level `run.json`
records the original guided invocation. A new guided run expects an empty
directory. For Figures 8 and 10, repeat the short CPU check in a fresh directory.

## Troubleshooting

| Symptom | Where to check |
|---|---|
| `nvidia-smi` fails | Check the driver and allocation on the execution host, or whether its container exposes the assigned GPU. |
| Torch install or native extension build fails | Read the corresponding `preparation/install-*.log`. Check the host wheel index, PyTorch/CUDA compatibility and, for native builds, `CUDA_HOME` and `nvcc`. |
| Hugging Face reports 401 or 403 | Confirm you can access the registered repository or dataset and that the token is available to the same shell. |
| Space check fails | Check both the HF cache and the work filesystem. The first holds originals; the second holds environments, outputs and generated checkpoints. |
| An older input directory lacks a completion receipt | The runner preserves it and regenerates verified inputs in the current work directory. |
| A stage stops on a memory limit | Check `supervision/*/memory.jsonl`. `session_pss_bytes` counts the stage session's resident memory, and `retained` covers the visible cgroup. A missing session sample falls back to the cgroup increase. The log also records kernel OOM counters. An explicit `host_memory_gib` budget applies to the stage. |
| A run stops after preparation | Check `paper_state.json` and the latest stage's log under `runs/`. Use `--resume` with the original settings after resolving the failure. |

For prepared offline runs, provide the verified paths and use `--offline`.
This controls Hugging Face downloads. Use a qualified existing Python
environment for offline package setup. The [runner guide](../quantization/docs/PAPER_RUNNER.md)
has the configuration fields and input identity checks.
