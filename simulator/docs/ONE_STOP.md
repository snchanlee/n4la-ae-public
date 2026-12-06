# Interactive simulator setup and execution

From the repository root:

```sh
./scripts/one_stop.sh
```

The wizard asks for smoke/full, output directory and CPU workers. Full also asks
whether to generate the report and figures (default yes). It checks Python,
available disk space, output permissions and optional environment support before
execution. Numerical simulation uses only the Python standard library, without
GPU, PDK, model weights or dataset downloads.

For read-only checks or an unattended run:

```sh
./scripts/one_stop.sh --check
./scripts/one_stop.sh smoke --output /path/to/new-smoke --non-interactive
PYTHON=python3.11 ./scripts/one_stop.sh full --output /path/to/new-full --workers 2 --non-interactive
./scripts/one_stop.sh full --output /path/to/new-full --workers 2 --no-figures --dry-run
```

`--check` does not install packages, create directories or start experiments.
`--dry-run` prints the exact commands without writes or subprocesses. Defaults
without an interactive terminal are smoke, a `results/smoke` output and at most
two workers. Workers cannot exceed the process CPU affinity. Check shared host
capacity before selecting a larger count.

Smoke calculates 48 points and compares them with the archived reference. Full
calculates 5,400 rows and verifies them. With figures enabled, it then runs the
report/replay stage and verifies the result again. The launcher stops at the
first failed phase and prints its log location.

Optional figures use the pinned packages in `requirements-figures.txt`. The
launcher automatically creates a separate private environment in
`OUTPUT.setup/env`, installs binary wheels there, and checks dependencies. No
system packages are installed. These plotting pins support Python 3.10–3.12;
on a Python 3.13 host use `PYTHON=python3.11` (or `python3.12`), or choose
`--no-figures` for standard-library simulation. Missing venv/ensurepip produces
guidance to install the matching Python host package. Internet access is needed
only for the optional package installation, not for numerical simulation.

The sibling setup directory keeps each attempt's phase logs, command plan and
state under `attempts/UNIQUE_ID/`; resuming preserves previous attempt files.
Its top-level `state.json` identifies the current attempt and phase. Starting
another attempt archives the previous completion receipt and removes the current
completion marker; a failed resume cannot leave a stale successful marker.
The setup directory stays separate from the numerical output directory so that a fresh
simulation can enforce its empty-output check. Keep one launcher per output.
Simulation results are under `OUTPUT/data`, reference checks under
`OUTPUT/validation`, and the full report at `OUTPUT/REPORT.md`.

Resume with the same source, mode and output:

```sh
PYTHON=python3.11 ./scripts/one_stop.sh full --output /path/to/new-full --workers 2 --resume --non-interactive
```

The existing simulator validates its source/input fingerprint before reusing
numerical checkpoints. A changed scenario/source requires a fresh output path.
Report generation is repeated when requested; resume is not a promise that
every plotting or reporting operation is skipped.

A passing reference comparison establishes agreement with the archived
analytical scenario. That scenario uses 192 GiB and a 4 pJ/bit energy proxy,
whereas the paper states 192 GB and 3.97 pJ/bit, and output-quantizer area is
accounted differently. This package does not establish exact paper/silicon/RTL
agreement; see [the artifact guide](ARTIFACT.md) for coverage and limitations.
