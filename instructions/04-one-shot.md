# 4. One-shot CPU and GPU Quick check

Run one shell command from the extracted artifact root to check the host,
reproduce Figures 8 and 10, and run the Qwen3-8B NVFP4 Quick PPL evaluation.

For GPU 0:

```sh
./instructions/one-shot.sh --gpu 0
```

Use the index of your assigned GPU.

Use `--python`, `--hf-home` or `--output` to select a Python 3.11 executable,
persistent cache or fresh result directory. On RTX 3090/4090 with R535, set
`N4LA_PAPER_QUALITY_CUDA=cu126` first. First-time setup and download may take
significantly longer than a repeat with a prepared environment.

![Actual one-shot result from a completed run](screenshots/real-one-shot.png)

The example uses GPU 0.

The screenshot illustrates the expected output format. Compare the two PPL
values against the B200 reference in [recorded results](../docs/RESULTS.md).
Quick checks execution compatibility only.

The script shows only the stages and key results, retaining full logs:

| File under the printed output directory | Contents |
|---|---|
| `check.log` | Host inventory and recommended experiments |
| `cpu.log`, `cpu/run.json` | CPU reproduction output and job report |
| `quick.log`, `quick/summary.json` | GPU evaluation output and two PPL values |

It exits nonzero on failures or missing/mismatched CPU checks and missing
Quick perplexity values. It never starts the full Table I or Table III runs.
