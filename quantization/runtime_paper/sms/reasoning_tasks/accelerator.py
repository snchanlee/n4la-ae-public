from __future__ import annotations

from .protocol import ReasoningPreset, ReasoningTaskSpec

ACCELERATOR_REASONING_V1 = ReasoningPreset(
    name="accelerator_reasoning_v1",
    tasks=(
        ReasoningTaskSpec(
            task="gsm8k_cot",
            num_fewshot=8,
            primary_metric="exact_match,strict-match",
            secondary_metrics=("exact_match,flexible-extract",),
            protocol=(
                "lm-eval GSM8K chain-of-thought, deterministic generation, "
                "1024-token generation cap, robust end-token stopping"
            ),
            max_gen_toks=1024,
            stop_sequences=("</s>", "<|im_end|>"),
        ),
        ReasoningTaskSpec(
            task="mmlu",
            num_fewshot=0,
            primary_metric="acc,none",
            protocol="zero-shot multiple-choice accuracy",
        ),
        ReasoningTaskSpec(
            task="minerva_math500",
            num_fewshot=4,
            primary_metric="math_verify,none",
            secondary_metrics=("exact_match,none",),
            protocol=(
                "lm-eval Minerva 4-shot prompt, deterministic generation, "
                "1024-token generation cap"
            ),
            max_gen_toks=1024,
        ),
    ),
    notes=(
        "M2XFP Table 4 uses DeepSeek-R1-Distill-Qwen with custom zero-shot "
        "LightEval prompts, chat templates, and sampled long-form generation; "
        "it does not evaluate standard MMLU.",
        "This preset fixes the public lm-eval protocols across all compared "
        "models and quantization variants so each method sees identical prompts "
        "and metrics.",
        "MicroScopiQ reports zero-shot downstream accuracy including MMLU, but "
        "does not report GSM8K or MATH-500.",
    ),
)
