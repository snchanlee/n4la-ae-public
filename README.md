# N4LA

**Shift-Dominant NVFP4 LLM Accelerator via Structured Power-of-Two Remapping**

HPCA 2027 artifact · SPR pruning, LLM evaluation, and analytical hardware simulation

📘 **New to this artifact?** Start with the [illustrated reviewer instructions](instructions/README.md).
They cover setup, CPU reproduction, GPU Quick, and a one-command workflow with actual terminal captures.

[Quick start](#quick-start) · [Experiments](#experiment-guide) · [Environment](docs/SETUP.md) ·
[Validation](docs/RESULTS.md)

## Quick start

Download `N4LA_HPCA2027_AE.zip` from the AE review entry and unpack it on Linux:

```sh
unzip N4LA_HPCA2027_AE.zip
cd n4la-ae
sha256sum -c --quiet MANIFEST.sha256
./run.sh --check
```

Choose a workflow:

| Workflow | Command | Requirements |
|---|---|---|
| **CPU reproduction** | `./run.sh --review` | Python 3.10+, no GPU or network |
| **One-shot CPU + GPU Quick** | `./instructions/one-shot.sh --gpu 0` | One assigned GPU, Python 3.11 |
| **Interactive experiments** | `./run.sh` | Depends on the selected experiment |
| **Environment setup** | `./setup.sh` | Check or prepare prerequisites |

Use the GPU index assigned to the run.

The one-shot script runs the host check, Figures 8 and 10, and Qwen3-8B NVFP4 Quick PPL, then prints the key results. See the [one-shot instructions](instructions/04-one-shot.md) for options and report files.

## Experiment guide

Start with the CPU figures, followed by GPU Quick. For a complete paper comparison, choose the corresponding experiment in the launcher.

| Paper result | How to run | Output to inspect |
|---|---|---|
| Figures 8 and 10 | `./run.sh --review` | `figure8/figure8_checks.json`, `figure10/figure10_checks.json` |
| Figure 10(c) bandwidth sweep | **Custom → Figure 10(c)** | `sweep/data/summary/model_averages.csv` |
| Qwen3-8B GPU Quick | **Quick** | `quick/summary.json` |
| Table I full quality | **Custom → Table I** | `<model>/summary.json` |
| Table III execution check | **Custom → Table III → First two questions per task** | `reasoning-smoke/summary.json` |
| Table III full reasoning | **Custom → Table III → Full Table III** | `reasoning/summary.json` |

Output paths are relative to the run directory printed by the launcher. `run.json` records the status, commands, logs and available results. Each run should use a fresh output directory.

### CPU hardware check

The CPU workflow runs offline and uses bundled analytical inputs. It checks 12 reported Figure 8 values and 13 Figure 10 values at the paper's printed precision. Figure 8 is recalculated from aggregate area and power totals; Figure 10 covers 216 system cases.

```sh
./run.sh --review --work-dir results/first-cpu
./run.sh --show results/first-cpu
```

For direct simulator use or plotting:

```sh
python3 simulator/tools/reproduce_hardware.py all --output results/hardware --workers 6
python3 simulator/reproduce.py full --output results/sim-full --workers 2
```

The second command produces the full 5,400-row bandwidth sweep. See [CPU instructions](instructions/02-cpu-reproduction.md) and [hardware scope](simulator/docs/PAPER_HARDWARE.md).

### GPU Quick check

Quick evaluates one WikiText-2 and one C4 window on Qwen3-8B NVFP4. It is a small execution check, not the full Table I accuracy experiment.

```sh
./setup.sh
./run.sh
```

Select **Quick**, enter an assigned GPU, cache and output paths, then confirm the run. Native execution requires Python 3.11 with `venv`, `ensurepip` and `sqlite3`, a compatible NVIDIA driver, and C development tools. The runner prepares pinned model and dataset inputs as needed.

The B200 is the reference GPU. Native Quick and SPR generation followed by Quick were also validated on RTX 3090, RTX 4090 and RTX PRO 6000 Blackwell for execution compatibility. On RTX 3090/4090 with R535, set `N4LA_PAPER_QUALITY_CUDA=cu126` before setup and execution.

[Step-by-step GPU instructions](instructions/03-gpu-quick.md) · [GPU requirements and compatibility](docs/SETUP.md#gpu-prerequisites)

### Interactive runner

Use arrow keys to navigate, Space to select multiple items, and Enter to confirm. The runner shows a plan before starting and displays progress during execution. `--plain` uses line prompts; `--plan` previews without execution.

```sh
./run.sh --plan
./run.sh --show /path/to/run-directory
```

All setup and run details, including the terminal screenshots, are in the [reviewer instructions](instructions/README.md).

## Docker

Docker is optional. Download `n4la-ae-hpca2027.tar.zst` and `SHA256SUMS.txt` alongside the ZIP. From the extracted artifact directory:

```sh
(cd .. && sha256sum --ignore-missing -c SHA256SUMS.txt)
zstd -dc ../n4la-ae-hpca2027.tar.zst | docker load
./docker-run.sh --check
./docker-run.sh --review
```

If only the ZIP is available, build the image with `docker build --platform linux/amd64 -t n4la-ae:hpca2027 .`. The archive loads the same tag. For GPU Quick on a dedicated host with an assigned GPU and NVIDIA Container Toolkit:

```sh
./docker-run.sh --gpus 0
```

The reference Docker image uses CUDA 13; the host needs a compatible driver. Model downloads need network access, and `HF_HOME` selects the persistent host cache.

See [Docker setup](docs/SETUP.md#docker-image) for volume mappings, rerunning results and additional requirements.

## Full paper comparisons

### Full quality

Select **Custom → Table I**, then the desired models and both NVFP4 and SPR-1:4 methods. The six original checkpoints total about 206 GiB. The largest Qwen3.5-122B-A10B and Nemotron-3-Super-120B-A12B evaluations require two B200s; the other evaluations and pruning stages use one.

Inspect a completed Qwen3-8B run in `results/quality/qwen3-8b/summary.json`.
If you have a separate CSV of paper comparison values, the comparison tool accepts it explicitly:

```sh
python3 tools/compare_quality.py --reference /path/to/paper_comparison.csv results/quality/qwen3-8b/summary.json
```

### Reasoning

Select **Custom → Table III → First two questions per task** for the limited execution check or **Full Table III** for the registered accuracy workflow. The limited check builds SPR once, evaluates both methods, uses a 1,024-token generation cap and runs the five registered GSM8K repeats. Its summary marks `limited_check: true`; inspect the four other scorers and both ten-request `gsm8k_smoke` entries.

For the full native run, use two assigned GPUs and approved Hugging Face access to GPQA:

```sh
python3.11 tools/run_paper_reasoning.py \
  --work-dir "$HOME/n4la-work/paper-reasoning" --gpus 0,1
```

The runner performs MMLU, AIME 2024, GPQA-Diamond, MATH-500 and the exact frozen GSM8K prompt protocol. It reuses the fused SPR export for GSM8K. The released workflow runs the four other tasks serially; the recorded full measurements used an independently audited batched configuration. See [reasoning setup](docs/SETUP.md#full-evaluation-and-existing-environments), [GPQA access](https://huggingface.co/datasets/Idavidrein/gpqa), and the [matched GSM8K runner](quantization/gsm8k-replay/run.py).

## Validation scope

See [validation and expected results](docs/RESULTS.md) for the scope and limitations of the short checks and full experiments. Each fresh run writes its own numerical results and report.

## Repository layout

| Directory | Contents |
|---|---|
| [`instructions/`](instructions/README.md) | Reviewer walkthrough and one-shot script |
| [`simulator/`](simulator/) | CPU analytical simulation and reference inputs |
| [`quantization/`](quantization/) | SPR generation, baselines, LLM evaluation, and matched GSM8K replay and frozen prompts |
| [`docs/`](docs/RESULTS.md) | Environment, validation scope, and setup details |

## Citation and terms

*N4LA: Shift-Dominant NVFP4 LLM Accelerator via Structured Power-of-Two Remapping*, HPCA 2027. Cite the paper and artifact release tag when reporting reproduction results.

Obtain model weights under their upstream terms. The hardware scope is analytical simulation and documented aggregate compute inputs. See the [distribution notices](NOTICE.md).
