# 3. Run the GPU Quick workflow

## Prepare the environment

```sh
./setup.sh
```

Use the setup wizard to check Python, prepare required environments, and
download pinned model/data inputs if needed.

![Actual environment setup menu](screenshots/real-setup.png)

## Preview the experiment

```sh
./run.sh --plan
```

Select **Quick · Qwen3-8B NVFP4 PPL** using the arrow keys and Enter.

![Actual Quick selection](screenshots/real-menu.png)

![Actual Quick execution plan](screenshots/real-plan.png)

The estimate is based on the B200 reference and excludes first-time package
installation and downloads. `--plan` does not run the experiment.

## Start the real run

```sh
./run.sh
```

1. Choose **Quick**.
2. Enter your assigned GPU index or UUID.

![Actual GPU selection prompt](screenshots/real-gpu-select.png)

3. Select Python 3.11 and a persistent Hugging Face cache.
4. Choose a new output directory and confirm **Start this run**.
5. Inspect `quick/summary.json` in the output directory for WikiText-2 and C4 PPL.

![Actual execution progress during Quick](screenshots/real-gpu-run.png)

![Actual completed Quick results](screenshots/real-gpu-results.png)

Quick evaluates one window per corpus; it is not the full Table I accuracy
workflow. The B200 reference is 7.6611 and 16.1418, respectively. The actual
RTX PRO 6000 Blackwell check in this walkthrough produced 7.6372 and 16.1509.
See [recorded results](../docs/RESULTS.md) for larger experiments.

For a non-interactive alternative, use [one-shot](04-one-shot.md).
