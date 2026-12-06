# CPU hardware reproduction

From the simulator directory, run:

```sh
python3 tools/reproduce_hardware.py figure8 --output results/figure8
python3 tools/reproduce_hardware.py figure10 --output results/figure10 --workers 6
```

Both commands use Python 3.10+ and the standard library. Use `all` to run both in
one output directory. The terminal shows the numerical results for both figures, with Figure 10 organized by batch size.
Add `--raw` to `figure10` or `all` for all 216 per-case tokens/s and mJ/token
values. The output CSVs retain full precision. Install `requirements-figures.txt` and add `--plot` for
the optional Figure 8 plot.

## Figure 8

Recalculates total compute area and power and normalized efficiency for ten
designs from the supplied aggregate PPA. Expect **12/12** reported values to
match the printed precision. The CSV gives totals and efficiencies. The
component breakdown and synthesis are outside this check.
See the [example checks](../reference/paper_hardware/figure8_checks.json).

## Figure 10

Computes 216 headline rows at 6,553.6 GB/s for six models, three designs, both
inference phases, both comparison modes, and batches 1, 16 and 256.
Expect **13/13** printed means to match Figures 10(a–b) and Section VI-F,
including 23.0% and 19.3% prefill energy reductions and 22.1% prefill and
8.1% decode throughput gains. Energy reductions are averaged arithmetically.
Throughput gains use the geometric mean of per-model throughput ratios minus
one. `figure10.csv` includes the per-model energy
breakdowns used in Figure 10(d). See the
[example checks and effective settings](../reference/paper_hardware/figure10_checks.json).

For Figure 10(c), run the [full 5,400-row sweep](../../instructions/02-cpu-reproduction.md)
and use `data/summary/model_averages.csv` plus the per-model rows in
`data/summary/n4la_bw_sensitivity.csv`. The execution uses the preserved
scenario parameters (192 GiB, 4 pJ/bit and 332 N4LA iso-area cores). For a
Figure 10(c) comparison, use the Dense-Mul CSV columns. The optional simulator
report plots label their own baselines.
