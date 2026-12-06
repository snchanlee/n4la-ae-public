from __future__ import annotations

from dataclasses import replace

from .aime24_deepseek import (
    AIME24_DEEPSEEK_INCLUDE_PATH,
    AIME24_DEEPSEEK_TASK,
)
from .gsm8k_deepseek import (
    GSM8K_DEEPSEEK_INCLUDE_PATH,
    GSM8K_DEEPSEEK_TASK,
)
from .gpqa_deepseek import (
    GPQA_DEEPSEEK_INCLUDE_PATH,
    GPQA_DEEPSEEK_TASK,
)
from .math500_deepseek import (
    MATH500_DEEPSEEK_INCLUDE_PATH,
    MATH500_DEEPSEEK_TASK,
)
from .protocol import ReasoningPreset, ReasoningTaskSpec

HUMANEVAL_8_INCLUDE_PATH = "sms/reasoning_tasks/configs/humaneval_8"
HUMANEVAL_32_INCLUDE_PATH = "sms/reasoning_tasks/configs/humaneval_32"

MATH500_MINERVA_4SHOT = ReasoningTaskSpec(
    task="minerva_math500",
    num_fewshot=4,
    primary_metric="math_verify,none",
    secondary_metrics=("exact_match,none",),
    protocol="lm-eval Minerva 4-shot prompt, deterministic generation, 1024-token generation cap",
    max_gen_toks=1024,
)

HUMANEVAL_8_INSTRUCT = ReasoningTaskSpec(
    task="humaneval_64_instruct",
    num_fewshot=0,
    primary_metric="pass@2,create_test",
    secondary_metrics=("pass@8,create_test",),
    protocol=(
        "project-owned HumanEval instruct task; full 164 problems, eight "
        "samples per problem, headline pass@2"
    ),
    generation_kwargs=(
        ("max_gen_toks", 1024),
        ("do_sample", True),
        ("temperature", 0.2),
        ("top_p", 0.95),
    ),
    repeats=8,
    model_max_length=4096,
    eval_task="humaneval_8_instruct",
    apply_chat_template=True,
    fewshot_as_multiturn=False,
    include_paths=(HUMANEVAL_8_INCLUDE_PATH,),
    seed_salt="humaneval",
)

HUMANEVAL_64_INSTRUCT = HUMANEVAL_8_INSTRUCT


def _humaneval_32_shard(index: int) -> ReasoningTaskSpec:
    task = f"humaneval_32_shard_{index}"
    return ReasoningTaskSpec(
        task=task,
        num_fewshot=0,
        primary_metric="pass@2,create_test",
        secondary_metrics=("pass@8,create_test", "pass@32,create_test"),
        protocol=(
            "project-owned HumanEval instruct task; contiguous half of the full "
            "164-problem set, 32 samples per problem"
        ),
        generation_kwargs=HUMANEVAL_8_INSTRUCT.generation_kwargs,
        repeats=32,
        model_max_length=4096,
        eval_task=task,
        apply_chat_template=True,
        fewshot_as_multiturn=False,
        include_paths=(HUMANEVAL_32_INCLUDE_PATH,),
        seed_salt="humaneval-n32",
        sampling_replay="batch_global",
    )


HUMANEVAL_32_SHARDS = (_humaneval_32_shard(0), _humaneval_32_shard(1))

DEEPSEEK_R1_HUMANEVAL_32 = ReasoningPreset(
    name="deepseek_r1_humaneval_n32_v1",
    tasks=HUMANEVAL_32_SHARDS,
    random_seed=42,
    apply_chat_template=True,
    seed_namespace="deepseek_r1_hf_v1",
    notes=(
        "HumanEval n=32 uses two explicit contiguous 82-problem shards.",
        "Sampling settings match the canonical HumanEval protocol; batch-global "
        "sampling enables continuous refilling within each shard.",
    ),
)


DEEPSEEK_R1_HF_V1 = ReasoningPreset(
    name="deepseek_r1_hf_v1",
    tasks=(
        ReasoningTaskSpec(
            task="mmlu",
            num_fewshot=5,
            primary_metric="acc,none",
            protocol="installed lm-eval OpenLLM v1 MMLU definition, 5-shot",
            model_max_length=4096,
            apply_chat_template=True,
            fewshot_as_multiturn=True,
            seed_salt="openllm-mmlu",
        ),
        ReasoningTaskSpec(
            task="gsm8k",
            num_fewshot=0,
            primary_metric="exact_match,none",
            protocol=(
                "project-owned DeepSeek-R1 GSM8K protocol: zero-shot boxed-answer "
                "prompt, one sampled response per problem"
            ),
            generation_kwargs=(
                ("max_gen_toks", 32768),
                ("do_sample", True),
                ("temperature", 0.6),
                ("top_p", 0.95),
                ("until", ("</s>", "<|im_end|>", "<|eot_id|>")),
            ),
            model_max_length=65536,
            eval_task=GSM8K_DEEPSEEK_TASK,
            apply_chat_template=True,
            fewshot_as_multiturn=False,
            include_paths=(GSM8K_DEEPSEEK_INCLUDE_PATH,),
            seed_salt="deepseek-gsm8k-boxed",
            sampling_replay="batch_global",
        ),
        HUMANEVAL_8_INSTRUCT,
        ReasoningTaskSpec(
            task="aime24",
            num_fewshot=0,
            primary_metric="exact_match,none",
            protocol="project-owned DeepSeek boxed-answer AIME24 task config v1",
            generation_kwargs=(
                ("max_gen_toks", 32768),
                ("do_sample", True),
                ("temperature", 0.6),
                ("top_p", 0.95),
                ("top_k", 50),
                ("until", ("</s>", "<|im_end|>", "<|eot_id|>")),
            ),
            repeats=8,
            model_max_length=65536,
            eval_task=AIME24_DEEPSEEK_TASK,
            apply_chat_template=True,
            fewshot_as_multiturn=False,
            include_paths=(AIME24_DEEPSEEK_INCLUDE_PATH,),
            seed_salt="aime24",
        ),
    ),
    notes=(
        "STALE/NON-HEADLINE: v1 applies the DeepSeek chat template to MMLU and "
        "must be retained only for forensic reproduction.",
        "DeepSeek-R1-Distill-Qwen HF protocol with task-local chat, generation, "
        "max-length, and deterministic seed settings.",
        "AIME24 uses a project-owned sampled task config over Maxwell-Jia/AIME_2024 "
        "with boxed-answer prompting and extraction.",
        "GSM8K uses the same DeepSeek math generation policy and boxed-answer "
        "scoring for every weight/activation axis.",
        "AIME24 and HumanEval retain every benchmark problem and use eight sampled "
        "responses per problem, reducing generation count by exactly 8x.",
        "GSM8K uses a fixed batch-global seed and batch width across axes; AIME24 "
        "and HumanEval retain request-local replay.",
        "HumanEval unsafe confirmation is restricted to this canonical task and "
        "requires the outer runner's isolated subprocess and resource limits.",
    ),
)


DEEPSEEK_R1_HF_V2 = replace(
    DEEPSEEK_R1_HF_V1,
    name="deepseek_r1_hf_v2",
    tasks=(
        replace(DEEPSEEK_R1_HF_V1.tasks[0], apply_chat_template=False),
        *DEEPSEEK_R1_HF_V1.tasks[1:],
    ),
    seed_namespace=DEEPSEEK_R1_HF_V1.name,
    notes=(
        "Production v2: MMLU uses its native `Answer:` boundary without chat "
        "templating; every other task setting is unchanged from v1.",
        *DEEPSEEK_R1_HF_V1.notes[1:],
    ),
)

DEEPSEEK_R1_MATH500_V1 = ReasoningPreset(
    name="deepseek_r1_math500_v1",
    tasks=(MATH500_MINERVA_4SHOT,),
    random_seed=42,
    apply_chat_template=True,
    seed_namespace=DEEPSEEK_R1_HF_V1.name,
    notes=(
        "MATH-500 uses the public lm-eval Minerva 4-shot deterministic protocol.",
    ),
)

DEEPSEEK_R1_MATH500_V2 = ReasoningPreset(
    name="deepseek_r1_math500_v2",
    tasks=(
        ReasoningTaskSpec(
            task=MATH500_DEEPSEEK_TASK,
            num_fewshot=0,
            primary_metric="math_verify,none",
            protocol=(
                "Open-R1 MATH-500 reproduction: zero-shot DeepSeek boxed-answer "
                "prompt, four sampled responses per problem"
            ),
            generation_kwargs=(
                ("max_gen_toks", 32768),
                ("do_sample", True),
                ("temperature", 0.6),
                ("top_p", 0.95),
                ("until", ("</s>", "<|im_end|>", "<|eot_id|>")),
            ),
            repeats=4,
            model_max_length=65536,
            eval_task=MATH500_DEEPSEEK_TASK,
            apply_chat_template=True,
            fewshot_as_multiturn=False,
            include_paths=(MATH500_DEEPSEEK_INCLUDE_PATH,),
            seed_salt="open-r1-math500",
        ),
    ),
    random_seed=42,
    apply_chat_template=True,
    seed_namespace="deepseek_r1_hf_v1",
    notes=(
        "MATH-500 follows the Open-R1 DeepSeek reproduction protocol with four "
        "responses per problem.",
    ),
)


def _math500_shard(index: int) -> ReasoningTaskSpec:
    task = f"{MATH500_DEEPSEEK_TASK}_shard_{index}"
    return replace(
        DEEPSEEK_R1_MATH500_V2.tasks[0],
        task=task,
        eval_task=task,
        protocol=(
            "Open-R1 MATH-500 reproduction: contiguous 250-problem shard, "
            "zero-shot DeepSeek boxed-answer prompt, four responses per problem"
        ),
    )


DEEPSEEK_R1_MATH500_SHARDED_V1 = ReasoningPreset(
    name="deepseek_r1_math500_sharded_v1",
    tasks=(_math500_shard(0), _math500_shard(1)),
    random_seed=DEEPSEEK_R1_MATH500_V2.random_seed,
    apply_chat_template=DEEPSEEK_R1_MATH500_V2.apply_chat_template,
    seed_namespace=DEEPSEEK_R1_MATH500_V2.seed_namespace,
    notes=(
        "MATH-500 is split into two disjoint contiguous 250-problem shards.",
        "Every generation and scoring setting matches deepseek_r1_math500_v2.",
    ),
)

DEEPSEEK_R1_GPQA_DIAMOND_V1 = ReasoningPreset(
    name="deepseek_r1_gpqa_diamond_v1",
    tasks=(
        ReasoningTaskSpec(
            task="leaderboard_gpqa_diamond",
            num_fewshot=0,
            primary_metric="acc_norm,none",
            protocol="Open LLM Leaderboard GPQA Diamond zero-shot normalized multiple-choice",
            apply_chat_template=False,
        ),
    ),
    random_seed=42,
    apply_chat_template=False,
    seed_namespace=DEEPSEEK_R1_HF_V1.name,
    notes=("GPQA Diamond uses the public Open LLM Leaderboard task definition.",),
)


def _gpqa_generative_shard(index: int) -> ReasoningTaskSpec:
    task = f"{GPQA_DEEPSEEK_TASK}_shard_{index}"
    return ReasoningTaskSpec(
        task=task,
        num_fewshot=0,
        primary_metric="exact_match,none",
        protocol=(
            "Open-R1 GPQA Diamond reproduction: contiguous 99-problem shard, "
            "zero-shot chain-of-thought, eight responses per problem"
        ),
        generation_kwargs=(
            ("max_gen_toks", 32768),
            ("do_sample", True),
            ("temperature", 0.6),
            ("top_p", 0.95),
            ("until", ("</s>", "<|im_end|>", "<|eot_id|>")),
        ),
        repeats=8,
        model_max_length=65536,
        eval_task=task,
        apply_chat_template=True,
        fewshot_as_multiturn=False,
        include_paths=(GPQA_DEEPSEEK_INCLUDE_PATH,),
        seed_salt="open-r1-gpqa-diamond",
    )


DEEPSEEK_R1_GPQA_GENERATIVE_SHARDED_V1 = ReasoningPreset(
    name="deepseek_r1_gpqa_generative_sharded_v1",
    tasks=(_gpqa_generative_shard(0), _gpqa_generative_shard(1)),
    random_seed=42,
    apply_chat_template=True,
    seed_namespace="deepseek_r1_hf_v1",
    notes=(
        "GPQA Diamond is split into two disjoint contiguous 99-problem shards.",
        "Eight responses per problem match the Open-R1 public reproduction.",
    ),
)


def _gpqa_generative_expanded_shard(
    original_shard: int,
    partition: int,
) -> ReasoningTaskSpec:
    task = f"{GPQA_DEEPSEEK_TASK}_shard_{original_shard}_part_{partition}"
    size = 50 if partition == 0 else 49
    return replace(
        _gpqa_generative_shard(original_shard),
        task=task,
        eval_task=task,
        protocol=(
            f"Open-R1 GPQA Diamond reproduction: {size}-problem partition "
            "of a canonical 99-problem shard, zero-shot chain-of-thought, "
            "eight responses per problem"
        ),
    )


DEEPSEEK_R1_GPQA_GENERATIVE_EXPANDED_V1 = ReasoningPreset(
    name="deepseek_r1_gpqa_generative_expanded_v1",
    tasks=tuple(
        _gpqa_generative_expanded_shard(original_shard, partition)
        for original_shard in range(2)
        for partition in range(2)
    ),
    random_seed=DEEPSEEK_R1_GPQA_GENERATIVE_SHARDED_V1.random_seed,
    apply_chat_template=DEEPSEEK_R1_GPQA_GENERATIVE_SHARDED_V1.apply_chat_template,
    seed_namespace=DEEPSEEK_R1_GPQA_GENERATIVE_SHARDED_V1.seed_namespace,
    notes=(
        "Each canonical 99-problem shard is split into 50- and 49-problem partitions.",
        "Canonical task and document identities preserve request-local sampling seeds.",
    ),
)
