"""Command-line argument schema; no model loading or numerical execution."""

import argparse


def build_parser(CALIB_SOURCE_CHOICES):
    parser = argparse.ArgumentParser(
        description="Prune a packed NVFP4 checkpoint and save a packed NVFP4 checkpoint",
    )
    parser.add_argument("--model", type=str, required=True, help="HF model name/path")
    parser.add_argument(
        "--source_checkpoint",
        type=str,
        required=True,
        help="Packed checkpoint dir, shard, or metadata.json",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Output directory"
    )
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--sr", type=float, default=0.70)
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--no_adaptive_sr", action="store_true")
    parser.add_argument("--quant_method", type=str, default="omniquant")
    parser.add_argument("--omniquant_iters", type=int, default=200)
    parser.add_argument("--gptq_group_size", type=int, default=128)
    parser.add_argument(
        "--max_shift_add",
        dest="max_m1",
        type=int,
        default=None,
        help="Per-16-code block SHIFT+ADD budget; use with --structured for 1:Q runs",
    )
    parser.add_argument("--lm_head_free", action="store_true")
    parser.add_argument(
        "--structured",
        type=str,
        default=None,
        help="Structured SHIFT+ADD pattern, e.g. 1:4. 0.5 counts as SHIFT.",
    )
    parser.add_argument(
        "--prune_space", type=str, default="runtime", choices=["auto", "runtime"]
    )
    parser.add_argument(
        "--no_struct_hoss",
        action="store_true",
        help="Disable structure-aware HOSS scale search (use absmax baseline)",
    )
    parser.add_argument(
        "--no_channel_perm",
        action="store_true",
        help="Disable Hessian-guided channel permutation (down_proj)",
    )
    parser.add_argument(
        "--no_psro",
        action="store_true",
        help="Disable PSRO (Post-Structural Scale Re-optimization). "
        "PSRO is ON by default for structured pruning.",
    )
    parser.add_argument(
        "--psro_hoss",
        action="store_true",
        help="PSRO-aware HOSS: use projection ratio R as the HOSS "
        "scale scoring metric instead of MSE.",
    )
    parser.add_argument(
        "--psro_hoss_layers",
        type=str,
        default="all",
        choices=["all", "attn", "mlp"],
        help="Apply PSRO-HOSS only to specific layer types.",
    )
    parser.add_argument(
        "--shift_refine",
        action="store_true",
        help="SCR (Shift-Code Refinement): coordinate-descent over "
        "non-SHIFT+ADD positions maximizing projection ratio R.",
    )
    parser.add_argument(
        "--shift_add_refine",
        action="store_true",
        help="SACR (SHIFT+ADD-Code Refinement): coordinate-descent over "
        "SHIFT+ADD positions {1.5,3,6}/6 maximizing projection "
        "ratio R. Preserves 1:Q constraint.",
    )
    parser.add_argument(
        "--scr_passes",
        type=int,
        default=10,
        help="Max SCR/SACR coordinate-descent passes (default 10).",
    )
    parser.add_argument(
        "--hess_damp",
        type=float,
        default=0.0,
        help="Hessian dampening fraction (Tikhonov): hp += damp * hp.mean().",
    )
    parser.add_argument(
        "--hess_damp_attn",
        type=float,
        default=None,
        help="Override hess_damp for attention layers only.",
    )
    parser.add_argument(
        "--hess_damp_mlp",
        type=float,
        default=None,
        help="Override hess_damp for MLP layers only.",
    )
    parser.add_argument(
        "--hess_damp_lm_head",
        type=float,
        default=None,
        help="Override hess_damp for lm_head/embed_out only. "
        "Useful because lm_head has very different H statistics "
        "(tied vocabulary projection).",
    )
    parser.add_argument(
        "--hess_damp_auto",
        action="store_true",
        help="Select per-layer Hessian damping at runtime from "
        "the Hessian diagonal spread. Uses the larger of "
        "the auto value and any manual layer override.",
    )
    parser.add_argument(
        "--hoss_points",
        type=int,
        default=12,
        help="Number of HOSS multiplier grid points (default: 12).",
    )
    parser.add_argument(
        "--recode_cost_mode",
        type=str,
        default="diagonal",
        choices=["diagonal", "magnitude", "uniform"],
        help="Greedy structural demotion cost. 'diagonal' is "
        "the SMS Hessian score, 'magnitude' drops H for "
        "the naive magnitude ablation, and 'uniform' "
        "keeps only legality/order effects.",
    )
    parser.add_argument(
        "--structural_swap_passes",
        type=int,
        default=15,
        help="Max passes for the budget-preserving structural "
        "swap search. Use 0 for Step-1-only ablations.",
    )
    parser.add_argument(
        "--recode_trace_path",
        type=str,
        default=None,
        help="Write per-layer demoted-vs-kept "
        "H_ii*delta^2 recoding score summaries to JSON.",
    )
    fp8_reround_group = parser.add_mutually_exclusive_group()
    fp8_reround_group.add_argument(
        "--fp8_final_reround",
        dest="fp8_final_reround",
        action="store_true",
        default=None,
        help="Round final combined scales back to the deployable FP8 scale grid.",
    )
    fp8_reround_group.add_argument(
        "--no_fp8_final_reround",
        dest="fp8_final_reround",
        action="store_false",
        help="Disable final FP8-grid rerounding even if SMS_FP8_FINAL_REROUND is set.",
    )
    parser.add_argument(
        "--hoss_max_mult",
        type=float,
        default=None,
        help="Extend the HOSS scale multiplier grid up to this value. "
        "Default uses SMS_HOSS_MAX_MULT or 1.0.",
    )
    parser.add_argument(
        "--hoss_extra_step",
        type=float,
        default=None,
        help="Step size for HOSS multipliers above 1.0. "
        "Default uses SMS_HOSS_EXTRA_STEP or 0.05.",
    )
    parser.add_argument(
        "--hess_refresh",
        action="store_true",
        help="SPBHR (Sequential Per-Block Hessian Refresh): at each "
        "transformer-block boundary, re-collect block Hessians "
        "for downstream layers using real activations from the "
        "already-pruned upstream blocks.",
    )
    parser.add_argument(
        "--hess_refresh_chunks",
        type=int,
        default=None,
        help="Number of 2048-token chunks per block-boundary Hessian "
        "refresh (default: 16 for structured, max(8, initial/4) for v12).",
    )
    parser.add_argument(
        "--hess_refresh_intra",
        action="store_true",
        help="Intra-block SPBHR: additionally refresh next "
        "role-group Hessian within the same block.",
    )
    parser.add_argument(
        "--hess_refresh_intra_roles",
        type=str,
        default=None,
        help="Comma-separated list of role-groups to refresh in "
        "intra-block SPBHR (subset of {qkv,o,gu,d}; "
        "projection aliases q/k/v/gate/up/down are accepted).",
    )
    parser.add_argument(
        "--hess_refresh_intra_skip_moe",
        action="store_true",
        help="Skip intra-block Hessian refresh after pruning "
        "MoE expert layers (refresh forward through 512 "
        "experts is ~10× the cost with negligible gain).",
    )
    parser.add_argument(
        "--routing_aware_moe",
        action="store_true",
        help="Weight per-expert Hessian by router gate² so each "
        "expert's H reflects its real routed-token "
        "distribution. Supports Nemotron-H expert "
        "linears and fused Qwen MoE tensors; fused Qwen "
        "collection remains active with "
        "--moe_fast_experts.",
    )
    parser.add_argument(
        "--moe_parallel",
        action="store_true",
        help="Prune MoE expert layers in parallel via per-GPU "
        "thread pool. Independent across experts within a "
        "MoE block; ~4× speedup on 4 GPUs. Implies "
        "--hess_refresh_intra_skip_moe (refresh would "
        "serialize the batch).",
    )
    parser.add_argument(
        "--moe_fast_experts",
        action="store_true",
        help="Use Hessian-free fast structured enforcement for "
        "routed MoE expert linears while keeping Hessian "
        "guidance for non-expert/shared layers. When "
        "combined with --routing_aware_moe, fused Qwen "
        "experts use their dedicated router-Hessian path.",
    )
    parser.add_argument(
        "--skip_moe_packed_prune",
        action="store_true",
        help="Leave packed MoE expert tensors untouched while "
        "pruning regular NVFP4 linear modules.",
    )
    parser.add_argument(
        "--skip_prune_regex",
        type=str,
        default=None,
        help="Regex over module names to leave untouched in "
        "the source checkpoint while pruning other "
        "eligible NVFP4 linears. Default off.",
    )
    parser.add_argument(
        "--native_pruner",
        action="store_true",
        help="Keep weights in packed NVFP4 throughout the prune "
        "(NVFP4PackedLinear modules); dense BF16 only "
        "materialized as a transient inside each forward / "
        "per-layer optimization. Drops persistent GPU "
        "memory by ~3× so 120B fits a single B200. Forward "
        "is bit-equivalent to BF16-dequant + F.linear (no "
        "FP4 activation quant). Recommended with "
        "--no_channel_perm.",
    )
    parser.add_argument(
        "--hess_ctx_size",
        type=int,
        default=500,
        help="Calibration paragraphs for Hessian context.",
    )
    parser.add_argument(
        "--hess_max_chunks",
        type=int,
        default=64,
        help="Cap on 2048-token chunks used for Hessian "
        "collection (internal; default 64 ≈ 131K tokens).",
    )
    parser.add_argument(
        "--no_fullh_psro",
        action="store_true",
        help="Disable Full-H PSRO scale; fall back to the "
        "diagonal-H approximation s* = Σhwr / Σhr² "
        "instead of the exact block quadratic "
        "s* = rᵀHw / rᵀHr (default ON when H is "
        "available).",
    )
    parser.add_argument(
        "--fullh_refine",
        action="store_true",
        help="Use the exact full-block Hessian objective for "
        "SCR/SACR coordinate refinement when Full-H PSRO "
        "is available. Default keeps the historical "
        "diagonal-H refinement path.",
    )
    parser.add_argument(
        "--code_refine",
        action="store_true",
        help="After SCR/SACR, greedily re-optimize each FP4 "
        "codepoint over the full codebook while preserving "
        "the 1:N structural count, then re-solve PSRO "
        "scale after each pass.",
    )
    parser.add_argument(
        "--code_refine_passes",
        type=int,
        default=1,
        help="Number of full-codebook greedy refinement passes "
        "when --code_refine is enabled.",
    )
    parser.add_argument(
        "--code_refine_roles",
        type=str,
        default=None,
        help="Comma-separated projection roles to run "
        "--code_refine on. Roles: q,k,v,o,gate,up,down. "
        "Default applies to every pruned non-MoE-fast "
        "linear layer.",
    )
    parser.add_argument(
        "--structural_search",
        type=str,
        default="swap",
        choices=["swap", "lane_diag", "lane_fullh", "lane_fullh_wide"],
        help="Search used after the fast 1:N collapse. "
        "'swap' is the historical collapsed-M1 swap path; "
        "'lane_diag' directly re-evaluates the single "
        "SHIFT+ADD lane per group with diagonal-H PSRO, "
        "including originally SHIFT-only lanes; "
        "'lane_fullh' uses the same compact lane search "
        "with the full block-Hessian PSRO objective; "
        "'lane_fullh_wide' additionally opens top-2 "
        "SHIFT-compatible choices for non-M1 lanes.",
    )
    parser.add_argument(
        "--structural_search_roles",
        type=str,
        default=None,
        help="Comma-separated projection roles that receive "
        "the selected structural_search. Other roles use "
        "the historical swap path. Roles: q,k,v,o,gate,"
        "up,down. Default applies to all layers.",
    )
    parser.add_argument(
        "--exact_refine_frac",
        type=float,
        default=0.0,
        help="Refine this fraction of highest-error blocks per "
        "layer with reduced exact 2^16 code/scale search "
        "(default off).",
    )
    parser.add_argument(
        "--exact_refine_max_blocks",
        type=int,
        default=0,
        help="Cap high-error blocks per layer for reduced exact "
        "refinement (default 0/off).",
    )
    parser.add_argument(
        "--exact_refine_topk",
        type=int,
        default=2,
        help="Candidate count per position for exact refine. "
        "Only 2 is currently implemented.",
    )
    parser.add_argument(
        "--exact_refine_roles",
        type=str,
        default=None,
        help="Comma-separated projection roles that receive "
        "exact refine. Roles: q,k,v,o,gate,up,down. "
        "Default applies to all eligible layers.",
    )
    parser.add_argument(
        "--act_refine_frac",
        type=float,
        default=0.0,
        help="Refine this fraction of highest-error blocks per "
        "layer using sampled activation reconstruction "
        "residuals (default off).",
    )
    parser.add_argument(
        "--act_refine_max_blocks",
        type=int,
        default=0,
        help="Cap high-error blocks per layer for activation "
        "residual refinement (default 0/off).",
    )
    parser.add_argument(
        "--act_refine_topk",
        type=int,
        default=2,
        help="Candidate count per position for activation "
        "refine. Only 2 is currently implemented.",
    )
    parser.add_argument(
        "--act_refine_samples",
        type=int,
        default=512,
        help="Raw input activation rows retained per layer for "
        "activation residual refinement.",
    )
    parser.add_argument(
        "--act_refine_roles",
        type=str,
        default=None,
        help="Comma-separated projection roles that receive "
        "activation residual refine. Roles: q,k,v,o,gate,"
        "up,down. Default applies to all eligible layers.",
    )
    parser.add_argument(
        "--hess_act_quant",
        type=str,
        default=None,
        choices=[None, "none", "bfp", "mxint"],
        help="Quantize Linear inputs during Hessian/statistics "
        "collection. Use bfp or mxint to make SMS "
        "recoding activation-quantization aware.",
    )
    parser.add_argument(
        "--hess_act_bits",
        type=int,
        default=4,
        help="Activation BFP bits used by --hess_act_quant bfp.",
    )
    parser.add_argument(
        "--hess_act_block_size",
        type=int,
        default=16,
        help="Activation BFP block size used by " "--hess_act_quant bfp.",
    )
    parser.add_argument(
        "--refine_act_quant",
        type=str,
        default=None,
        choices=[None, "none", "bfp", "mxint", "fp8_e4m3"],
        help="Quantize only the retained activation samples "
        "used by act/row/block refinement. Hessian "
        "placement remains unaffected.",
    )
    parser.add_argument(
        "--refine_act_bits",
        type=int,
        default=8,
        help="Activation BFP bits used by " "--refine_act_quant bfp.",
    )
    parser.add_argument(
        "--refine_act_block_size",
        type=int,
        default=16,
        help="Activation BFP block size used by " "--refine_act_quant bfp.",
    )
    parser.add_argument(
        "--act_refine_match_raw",
        action="store_true",
        help="For activation residual refinement, score "
        "candidate outputs as Q(X)W_hat against raw "
        "XW_ref. This lets the checkpoint absorb part "
        "of BFP activation quantization error without a "
        "runtime outlier path.",
    )
    parser.add_argument(
        "--row_scale_refine",
        action="store_true",
        help="Closed-form per-output-row scale correction using "
        "the retained activation samples. Preserves the "
        "1:N FP4 code assignment and uses "
        "--act_refine_samples as the sample cap.",
    )
    parser.add_argument(
        "--row_scale_refine_clip",
        type=float,
        default=0.25,
        help="Relative per-row scale clamp for " "--row_scale_refine.",
    )
    parser.add_argument(
        "--row_scale_refine_roles",
        type=str,
        default=None,
        help="Comma-separated projection roles that receive "
        "row scale refine. Roles: q,k,v,o,gate,up,down. "
        "Default applies to all eligible layers.",
    )
    parser.add_argument(
        "--block_scale_refine",
        action="store_true",
        help="Coordinate-descent per-block scale correction "
        "using retained activation samples. FP4 codes and "
        "the 1:N assignment are fixed.",
    )
    parser.add_argument(
        "--block_scale_refine_passes",
        type=int,
        default=1,
        help="Coordinate-descent passes for " "--block_scale_refine.",
    )
    parser.add_argument(
        "--block_scale_refine_clip",
        type=float,
        default=0.25,
        help="Relative per-block scale clamp for "
        "--block_scale_refine. Use a negative value for "
        "unclamped updates.",
    )
    parser.add_argument(
        "--block_scale_refine_roles",
        type=str,
        default=None,
        help="Comma-separated projection roles that receive "
        "block scale refine. Roles: q,k,v,o,gate,up,down. "
        "Default applies to all eligible layers.",
    )
    parser.add_argument(
        "--calib_source",
        type=str,
        default="wikitext",
        choices=CALIB_SOURCE_CHOICES,
        help="Calibration corpus for Hessian collection "
        "(default wikitext). 'c4' = allenai/c4 en train "
        "stream, 'mixed' = 50/50 interleave, "
        "'external_mix' is a non-Wiki/C4 mix of small "
        "public text datasets.",
    )
    parser.add_argument(
        "--fp8_scale_aware",
        action="store_true",
        help="Round PSRO scale to FP8 e4m3 grid before the "
        "SCR refinement so codes compensate for the "
        "save-time scale rounding. Strict mathematical "
        "improvement (no free parameters).",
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
