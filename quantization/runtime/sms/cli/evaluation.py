"""Command-line argument schema; no model loading or numerical execution."""

import argparse


def build_parser(
    CALIB_SOURCE_CHOICES,
    REASONING_PRESETS,
    RTL_POSTSCALE_QUANTS,
    RTL_POSTSCALE_SCALE_MODES,
    TASK_SUITES,
):
    parser = argparse.ArgumentParser(
        description="Evaluate or inspect a saved SMS checkpoint",
        epilog=(
            "Examples:\n"
            "  python -m sms.evaluator --checkpoint output/final_sms_20260510/8b_1of8/Llama-3.1-8B-Instruct-NVFP4/checkpoint/max2_pruned_nvidia_nvfp4_s1of8f --show_metadata\n"
            "  python -m sms.evaluator --model nvidia/Llama-3.1-8B-Instruct-NVFP4 --checkpoint output/final_sms_20260510/8b_1of8/Llama-3.1-8B-Instruct-NVFP4/checkpoint/max2_pruned_nvidia_nvfp4_s1of8f --skip_acc\n"
            "  python -m sms.evaluator --checkpoint output/final_sms_20260510/8b_1of8/Llama-3.1-8B-Instruct-NVFP4/checkpoint/max2_pruned_nvidia_nvfp4_s1of8f/weights-00000.safetensors --list_weights\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", type=str, help="HF model name/path for evaluation")
    parser.add_argument(
        "--checkpoint", type=str, help="Checkpoint dir, shard, or metadata.json"
    )
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--skip_acc", action="store_true")
    parser.add_argument("--acc_batch", default="auto")
    parser.add_argument("--acc_limit", type=float, default=None)
    parser.add_argument(
        "--acc_suite",
        default="base",
        choices=sorted(TASK_SUITES),
        help="lm-eval downstream accuracy suite. Default "
        "'base' preserves the historical SMS AvgAcc. "
        "Use 'qa' or 'base_qa' for common QA tasks; "
        "'popular' additionally includes MMLU and "
        "TruthfulQA MC2.",
    )
    parser.add_argument(
        "--acc_tasks",
        type=str,
        default=None,
        help="Comma-separated lm-eval task names. Overrides "
        "--acc_suite when provided.",
    )
    parser.add_argument(
        "--acc_num_fewshot",
        type=int,
        default=0,
        help="lm-eval num_fewshot. Use -1 to keep each "
        "task's default few-shot setting.",
    )
    parser.add_argument(
        "--acc_max_batch_size",
        type=int,
        default=None,
        help="Upper bound for lm-eval auto batch-size probing. "
        "Defaults to a GPU-memory heuristic; "
        "SMS_EVAL_ACC_MAX_BATCH_SIZE is used when this is omitted.",
    )
    parser.add_argument(
        "--reasoning_preset",
        choices=sorted(REASONING_PRESETS),
        default=None,
    )
    parser.add_argument("--reasoning_batch", default="auto")
    parser.add_argument("--reasoning_max_batch_size", type=int, default=32)
    parser.add_argument("--reasoning_limit", type=float, default=None)
    parser.add_argument("--ppl_iters", type=int, default=None)
    parser.add_argument(
        "--skip_ppl",
        action="store_true",
        help="Skip Wiki/C4 PPL and run accuracy only.",
    )
    parser.add_argument(
        "--ppl_batch",
        default="auto",
        help="Sliding-window PPL batch size. Use an integer, "
        "or 'auto' to probe the largest safe batch "
        "(default: auto).",
    )
    parser.add_argument(
        "--ppl_max_batch_size",
        type=int,
        default=None,
        help="Upper bound for --ppl_batch auto probing. "
        "SMS_EVAL_PPL_MAX_BATCH_SIZE is used when omitted.",
    )
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument(
        "--no_fp4_sim",
        action="store_true",
        help="Disable FP4 simulation for original/dense evals. Packed checkpoints are always evaluated as saved.",
    )
    parser.add_argument("--native_runtime", action="store_true")
    parser.add_argument("--list_weights", action="store_true")
    parser.add_argument("--list_tensors", action="store_true")
    parser.add_argument("--show_metadata", action="store_true")
    parser.add_argument(
        "--query",
        action="append",
        default=[],
        help="Metadata lookup or equality check: key or key=value",
    )
    parser.add_argument(
        "--save_json", type=str, default=None, help="Optional JSON output path"
    )
    parser.add_argument(
        "--eval_resume_dir",
        type=str,
        default=None,
        help="Persistent batch journal directory. Defaults beside --save_json "
        "or to outputs/eval_resume/<configuration hash>.",
    )
    parser.add_argument(
        "--act_quant",
        type=str,
        default="bf16",
        choices=["bf16", "bfp", "fp8_e4m3", "mxint"],
        help="Activation quantization: bf16 (none), bfp (block FP), fp8_e4m3 (FP8 E4M3 saturated), mxint (MicroScopiQ-style MX-INT)",
    )
    parser.add_argument(
        "--act_bits", type=int, default=8, help="BFP mantissa bits (default: 8)"
    )
    parser.add_argument(
        "--act_block_size", type=int, default=16, help="BFP block size (default: 16)"
    )
    parser.add_argument(
        "--act_bfp_scale",
        default="float32",
        help="BFP activation shared-scale mode. Use e8m0 "
        "for the main SMS BFP8 setting; float32 keeps "
        "the legacy unconstrained software scale.",
    )
    parser.add_argument(
        "--act_bfp_scale_mult",
        type=float,
        default=1.0,
        help="Positive multiplier applied to BFP activation " "block scales.",
    )
    parser.add_argument(
        "--act_bfp_percentile",
        type=float,
        default=100.0,
        help="Percentile used for BFP activation block scale "
        "selection. 100 uses absmax.",
    )
    parser.add_argument(
        "--act_bfp_mse_radius",
        type=int,
        default=2,
        help="Candidate radius for *_mse BFP scale modes.",
    )
    parser.add_argument(
        "--act_skip_lm_head",
        action="store_true",
        help="Skip activation quantization on lm_head/embed_out.",
    )
    parser.add_argument(
        "--act_skip_attention",
        action="store_true",
        help="Skip activation quantization on attention Linear modules.",
    )
    parser.add_argument(
        "--act_skip_nonlinear",
        action="store_true",
        help="Skip activation quantization on known nonlinear consumers.",
    )
    parser.add_argument(
        "--act_skip_mlp",
        action="store_true",
        help="Skip activation quantization on MLP/FFN Linear modules.",
    )
    parser.add_argument(
        "--rtl_full_sim",
        action="store_true",
        help="Enable RTL-style post-scaling accuracy "
        "simulation by quantizing Linear-like module "
        "outputs after GEMM. This models post-scale "
        "rounding/saturation, not raw RTL accumulators.",
    )
    parser.add_argument(
        "--rtl_postscale_quant",
        default="bf16",
        choices=RTL_POSTSCALE_QUANTS,
        help="Post-scaling unit output format used by " "--rtl_full_sim.",
    )
    parser.add_argument(
        "--rtl_postscale_bits",
        type=int,
        default=8,
        help="Signed BFP output bits for " "--rtl_postscale_quant bfp.",
    )
    parser.add_argument(
        "--rtl_postscale_block_size",
        type=int,
        default=16,
        help="Last-dimension block size for " "--rtl_postscale_quant bfp.",
    )
    parser.add_argument(
        "--rtl_postscale_scale",
        default="e8m0",
        choices=RTL_POSTSCALE_SCALE_MODES,
        help="BFP scale grid for --rtl_postscale_quant bfp.",
    )
    parser.add_argument(
        "--rtl_include_lm_head",
        action="store_true",
        help="Also apply RTL postscale simulation to lm_head. "
        "Default skips lm_head.",
    )
    parser.add_argument(
        "--rtl_accum_quant",
        default="none",
        choices=["none"],
        help="Accumulator quantization model. Only 'none' is "
        "currently supported because the hook sees "
        "post-matmul module outputs.",
    )
    parser.add_argument(
        "--act_smoothquant",
        action="store_true",
        help="Apply eval-time SmoothQuant preconditioning "
        "before activation quantization: W*=s offline "
        "in the loaded dense model and runtime x/=s "
        "via pre-hook. This is a fast quality probe; it "
        "does not repack W*s into a deployable NVFP4 "
        "checkpoint.",
    )
    parser.add_argument(
        "--act_smooth_calib_source",
        default="pg19_fineweb",
        choices=CALIB_SOURCE_CHOICES,
        help="Calibration corpus for --act_smoothquant.",
    )
    parser.add_argument(
        "--act_smooth_calib_chunks",
        type=int,
        default=8,
        help="Number of 2048-token chunks for " "--act_smoothquant calibration.",
    )
    parser.add_argument(
        "--act_smooth_ctx_size",
        type=int,
        default=256,
        help="Number of calibration texts concatenated for " "--act_smoothquant.",
    )
    parser.add_argument(
        "--act_smooth_alpha",
        type=float,
        default=1.0,
        help="SmoothQuant alpha for --act_smoothquant.",
    )
    parser.add_argument(
        "--act_smooth_min_scale",
        type=float,
        default=1.0,
        help="Minimum SmoothQuant scale.",
    )
    parser.add_argument(
        "--act_smooth_max_scale",
        type=float,
        default=1.0e4,
        help="Maximum SmoothQuant scale.",
    )
    parser.add_argument(
        "--act_smooth_power2",
        action="store_true",
        help="Round SmoothQuant scales to nearest power of "
        "two, approximating cheaper exponent-bias "
        "hardware.",
    )
    parser.add_argument(
        "--act_smooth_include_lm_head",
        action="store_true",
        help="Also apply SmoothQuant to lm_head/embed_out. "
        "Default skips them to avoid tied embedding "
        "side effects.",
    )
    parser.add_argument(
        "--act_smooth_activation_compensate",
        action="store_true",
        help="Do not mutate weights. Quantize Linear inputs "
        "as q(x/s)*s using SmoothQuant per-channel "
        "scales. With --act_smooth_power2, this "
        "approximates a per-lane exponent-bias hardware "
        "path while preserving aligned activation blocks.",
    )
    parser.add_argument(
        "--act_smooth_scale_mode",
        default="smoothquant",
        choices=["smoothquant", "act_abs", "act_block"],
        help="Scale rule used by "
        "--act_smooth_activation_compensate. "
        "smoothquant uses the original SmoothQuant "
        "formula; act_abs uses activation absmax only; "
        "act_block only compensates activation outliers "
        "relative to their local channel block.",
    )
    parser.add_argument(
        "--act_smooth_scale_block_size",
        type=int,
        default=16,
        help="Channel block size for " "--act_smooth_scale_mode act_block.",
    )
    parser.add_argument(
        "--act_smooth_scale_block_reduce",
        default="geomean",
        choices=["mean", "max", "geomean"],
        help="Reducer for the local activation block baseline "
        "used by --act_smooth_scale_mode act_block.",
    )
    parser.add_argument(
        "--act_smooth_scale_beta",
        type=float,
        default=1.0,
        help="Exponent applied to activation-only scale modes.",
    )
    parser.add_argument(
        "--act_smooth_outlier_per_block",
        type=int,
        default=0,
        help="For --act_smooth_activation_compensate, preserve "
        "the top-K calibration activation channels in "
        "each block outside the main BFP quantizer.",
    )
    parser.add_argument(
        "--act_smooth_outlier_block_size",
        type=int,
        default=16,
        help="Channel block size for " "--act_smooth_outlier_per_block.",
    )
    parser.add_argument(
        "--act_smooth_outlier_format",
        default="bf16",
        choices=["bf16", "fp8_e4m3"],
        help="Representation used for preserved activation " "outlier channels.",
    )
    parser.add_argument(
        "--act_smooth_outlier_dynamic",
        action="store_true",
        help="Select activation outlier lanes per runtime "
        "input block instead of using calibration-fixed "
        "channel masks.",
    )
    parser.add_argument(
        "--act_smooth_ln_fuse",
        action="store_true",
        help="Simulate a deployable SmoothQuant path by "
        "absorbing x/s into the preceding LayerNorm/"
        "RMSNorm and applying W*=s to norm-fed linears "
        "instead of using a runtime activation pre-hook.",
    )
    parser.add_argument(
        "--act_smooth_block_scale_size",
        type=int,
        default=0,
        help="Share SmoothQuant scale across fixed input "
        "channel blocks before folding. Use 16 to "
        "approximate fusing W*=s into NVFP4 microblock "
        "scales. 0 keeps per-channel scales.",
    )
    parser.add_argument(
        "--act_smooth_block_reduce",
        default="mean",
        choices=["mean", "max", "geomean"],
        help="Reducer used when --act_smooth_block_scale_size " "is nonzero.",
    )
    parser.add_argument(
        "--act_smooth_requant_nvfp4",
        action="store_true",
        help="After LayerNorm/RMSNorm fused SmoothQuant, "
        "requantize affected Linear weights through "
        "packed NVFP4 with the structural SHIFT+ADD "
        "constraint, then evaluate the dequantized "
        "roundtrip weights.",
    )
    parser.add_argument(
        "--act_smooth_requant_quarter",
        type=int,
        default=8,
        help="Structured group size for " "--act_smooth_requant_nvfp4. Use 8 for 1:8.",
    )
    parser.add_argument(
        "--act_smooth_requant_keep_shift_add",
        type=int,
        default=1,
        help="Allowed SHIFT+ADD codepoints per structured "
        "group during --act_smooth_requant_nvfp4.",
    )
    parser.add_argument(
        "--c4", action="store_true", help="Also compute C4-validation PPL"
    )
    parser.add_argument(
        "--c4_samples",
        type=int,
        default=2048,
        help="Number of C4 validation documents to use",
    )
    parser.add_argument(
        "--eval_text_cache_dir",
        type=str,
        default=None,
        help="Optional directory containing reproducible "
        "WikiText/C4 evaluation text caches",
    )
    parser.add_argument(
        "--c4_ppl_iters",
        type=int,
        default=None,
        help="Optional cap on C4 sliding windows",
    )
    parser.add_argument(
        "--monitor_jsonl",
        type=str,
        default=None,
        help="Write resource samples/events as JSONL.",
    )
    parser.add_argument(
        "--monitor_interval",
        type=float,
        default=None,
        help="Resource monitor sample interval in seconds.",
    )
    return parser
