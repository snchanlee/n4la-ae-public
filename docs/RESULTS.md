# Validation and expected results

The following rows are the primary evaluation targets. Relative error is
`100 * abs(measured - paper) / abs(paper)`. Accuracy differences can also be
read in percentage points. Fresh runs produce their own numerical reports.

| Paper result | Validation evidence | Scope |
|---|---|---|
| Table I, NVFP4 and SPR-1:4 on six models | 36/36 WikiText PPL, C4 PPL and AvgAcc values within 5% | Full frozen WikiText/C4 windows and 19,965 zero-shot documents per case |
| Table III, paired reasoning means | 10/10 means within 5% | Full B200 measurements. The four tasks other than GSM8K used an independently audited batched configuration. The default public reasoning runner is serial. |
| Table III, GSM8K matched protocol | Paired mean, improvement and CI endpoints within 5% | Exact paper prompts, five repeats and 6,595 fresh responses per method. Repeat SDs are descriptive and differ from the paper. |
| Figure 8, compute totals and normalized efficiencies | All 10 designs and 12/12 reported values at printed precision | Recalculated from supplied area and power totals. Component buckets and underlying implementation are outside scope. |
| Figure 10, system headline values | 13/13 means at printed precision from 216 fresh CPU cases | The full sweep provides the bandwidth series. The workflow uses the preserved 192 GiB, 4 pJ/bit and 332-core settings. |
| Archived analytical scenario | 5,400 records with exact scenario coverage | Bundled comparison uses the archived input settings. See [simulator scope](../simulator/docs/PAPER_HARDWARE.md). |

The 46 central comparisons combine separate validated runs. The final comparison
uses the matched paper prompts. The main public launcher can run the registered request
grids. Its environment, scheduler and input preparation options affect numerical
reproducibility and runtime. The runner computes new results from model weights and inputs.

The [matched GSM8K runner](../quantization/gsm8k-replay/run.py) uses the exact frozen
prompt inputs and archived generation and scoring settings. Its BFP8
activation path is accuracy emulation with BF16 GEMM. The full validation
used the audited original replay. The released wrapper is validated
separately with five-request smoke runs for each variant on two B200s.
Quick evaluator and full simulator checks are available through the documented
reproduction workflows.

The audit covers all 321 reference fields. It records 46 central values within
5%, five response-count matches, three statistic values within 5%, two SD
values outside 5%, ten non-comparable statistics and 255 fields not run in
this comparison. Other formats and ratios, ablations, and private hardware
implementation results are outside the primary verification targets.
