# Six-model quality backend

The unified paper executor uses `n4la_ae.paper_quality` to plan isolated generation
and evaluation stages. The coordinator owns actual GPU leases, admission, logging
and signal forwarding. Workers never select an unallocated GPU.

The six model profiles in `recipes/paper_models.json` cover the exact paper names,
including Qwen3.6-35B-A3B. The default comparison is original NVIDIA NVFP4 against
newly generated SPR1:4. Unregistered methods/ratios fail explicitly. Model and
checkpoint inputs are separate: the former provides pinned HF configuration and
tokenizer/custom code; the latter provides original packed tensors. Original HF
ModelOpt checkpoints use a guarded, nonmutating symlink view. An archived SPR
checkpoint is rejected as an original input.

Generation keeps the paper's model-specific full recipe even in quick mode:
PG19/FineWeb 4000+4000 interleaved chunks, selection seed11/global seed1234,
128 Hessian sequences of2048 tokens (ctx-size3000), HOSS12 and SCR24. All six
recorded original generation environments set SMS_FP8_FINAL_REROUND=0. The
portable driver retains this explicitly. New calibration selection is recorded;
historical selection/token identity is checked only when its independent
provenance is actually available. A historical SPR weight is never adopted.

Generation uses one GPU. Evaluation uses one GPU for8B/9B/35B/30B and two for
122B/120B, matching the qualified paths. The coordinator releases leases between
stages. Numerical code is vendored in runtime_paper; source_manifest.json binds
all86 source files.82 remain byte-identical to the verified archived runtime.
Four driver/loader files have explicit portability, provenance, logging/accuracy
opt-in and dynamic-namespace guard changes; arithmetic modules/kernels are intact.

Evaluation keeps the native packed/BFP8 route and fused-expert/Mamba audits.
It executes both Wiki and C4, then all six official zero-shot raw-accuracy tasks:
ARC-Easy, ARC-Challenge, HellaSwag, WinoGrande, PIQA and BoolQ. The harness return
and per-document scores are retained. Full AvgAcc requires the exact official
unique doc-ID sets (2376,1172,10042,1267,1838,3270); a missing metric or zero
placeholder cannot pass. AvgAcc is the unweighted mean of six per-task percentage
scores as emitted by the established evaluator. Quick runs have explicit PPL and
accuracy caps and return accuracy_scope=limited. Full ignores all quick caps.

PPL coverage is derived from the actual pinned tokenizer and current frozen
texts, not a universal historical window count. Completed journals must reach
that full/explicitly limited coverage. C4 full means the frozen2048 validation
documents, not the complete C4 dataset. No native accelerator throughput claim
is made by this accuracy emulation.

API: plan_quality(config,model_key,method,output) returns serializable stages;
collect_quality(plan) validates actual outputs and returns normalized PPL,
AvgAcc, task scores and document counts. run_quality(plan,execute=callback) is
an orchestration convenience. No static paper score is read to generate results.

CPU validation: tests/test_paper_quality.py has11 passing checks including all six
GPU-stage profiles, exact Qwen3.6 identity, full protocol caps, rejecting adopted
SPR, official denominator completeness and limited-vs-full accuracy labels.
Actual current public-run GPU validation is the coordinator's separate task.
