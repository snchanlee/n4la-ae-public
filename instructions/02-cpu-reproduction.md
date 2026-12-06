# 2. Reproduce Figures 8 and 10 offline

From the extracted `n4la-ae/` directory:

```sh
./run.sh --review --work-dir results/first-cpu
./run.sh --show results/first-cpu
```

The CPU workflow needs no GPU or network and uses the bundled inputs. Choose
a new output directory for each run.

![Actual Figure 8 and Figure 10 results](screenshots/real-cpu.png)

Figure 8 shows area, power, and efficiency from the supplied physical totals.
For N4LA-1:4, for example, the displayed values are 0.091793 mm², 37.489 mW,
11.156 TOPS/mm² and 27.315 TOPS/W. This is analytical reproduction, not new
hardware synthesis.

Figure 10 shows the energy and throughput differences from 216 system cases.
For example, prefill at batch size 16 has 23.022% energy reduction against
Dense-Mul and 22.089% throughput gain.

| File under `results/first-cpu` | Expected |
|---|---|
| `run.json` | Both jobs complete |
| `figure8/figure8_checks.json` | 12/12 matches at paper precision |
| `figure10/figure10_checks.json` | 13/13 matches at paper precision |

Next: [GPU Quick](03-gpu-quick.md).
