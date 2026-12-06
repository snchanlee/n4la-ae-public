# Artifact description

Paths below are relative to the repository root unless stated otherwise.

## Contents

- `reproduce.py`: portable smoke, full-sweep, report, and reference-check entrypoint.
- `simulator/`: analytical mapper, timing/traffic/energy model, scenario driver, and independent validation/report code.
- `reference/`: compact archived result tables for post-run comparison. The simulation never reads these tables to generate results.
- `requirements-figures.txt`: optional plotting dependencies.

No model weights, tokenizer, evaluation datasets, RTL source, netlist, PDK data, or proprietary EDA executable is needed or included. The model metadata describes layer and tensor shapes; it does not contain trained tensors.

## Reproduction modes

`smoke` runs 48 headline-bandwidth points for two models and checks them against the matching rows in the archived results. `full` recomputes the 5,400-point table and performs the simulator's built-in consistency checks. `report` runs independent capacity, traffic, energy, and deterministic-replay checks, emits tables and plots, then checks the generated table against the archive. `verify` checks an existing smoke or full result directory.

The core simulation uses Python's standard library and requires Linux and Python 3.10 or newer; full-sweep multiprocessing uses POSIX fork. The recorded reference environment is Python 3.11.10. Figure generation requires NumPy 2.0.1 and Matplotlib 3.10.5 (the versions in `requirements-figures.txt`). Execution is CPU-only; the worker count defaults to two and is configurable.

## Scope and limits

The model uses supplied PPA, timing, memory-profile, and architectural parameters. Those inputs are preserved values from prior analyses; this artifact does not rerun synthesis, CACTI, RTL timing, or power estimation. Its HBM bandwidth sweep consists of assumed payload rates, including rates above the nominal eight-stack peak. DRAM energy uses a fixed proxy. It omits continuous batching, multi-card communication, host and allocator overhead, and measured HBM/controller idle power. Iso-throughput is a core-count/product-throughput convention; finite operator and drain timing can yield different end-to-end latency.

The report should be cited as an analytical model result. Do not describe it as cycle-accurate RTL simulation, post-layout measurement, or an exact reproduction of the paper's parameter set.
