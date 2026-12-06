from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from .eval_resume import install_resumable_lm_eval_cache
from .nemotron_generation import nemotron_generation_compat
from .reasoning_tasks.aime24_deepseek import (
    AIME24_DEEPSEEK_TASK,
    extract_aime_boxed_answer,
)
from .reasoning_tasks.accelerator import ACCELERATOR_REASONING_V1
from .reasoning_tasks.continuous_hf import (
    ContinuousBatchingOptions,
    ContinuousHFLM,
)
from .reasoning_tasks.deepseek import DEEPSEEK_R1_HF_V1, DEEPSEEK_R1_HF_V2
from .reasoning_tasks.execution import (
    allows_unsafe_humaneval,
    generation_kwargs,
    task_payload,
    task_manager,
    task_seed,
    uses_request_local_sampling,
)
from .reasoning_tasks.generation_recovery import (
    install_prefix_recovery,
    recovery_event_count,
)
from .reasoning_tasks.preset_registry import (
    REASONING_PRESETS,
    resolve_reasoning_preset,
    select_task_specs,
    validate_reasoning_protocol,
)
from .reasoning_tasks.protocol import (
    ReasoningConfigError,
    ReasoningPreset,
    ReasoningTaskSpec,
)
from .reasoning_tasks.reporting import (
    ReasoningRunResult,
    ReasoningTaskResult,
    extract_task_metrics,
    serialize_complete_spec,
)
from .reasoning_tasks.runtime import (
    EvaluationArguments,
    EvaluationModel,
    ReasoningEvaluationError,
    SimpleEvaluate,
    TaskModelPool,
    model_device,
    model_for_task,
)
from .reasoning_tasks.sampling import SamplingSeedPlan, StatelessSamplingModel
from .reasoning_tasks.unsafe import require_humaneval_isolation

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedTokenizerBase

def run_reasoning_tasks(
    *,
    lm: EvaluationModel | TaskModelPool,
    preset: str | ReasoningPreset,
    batch_size: str | int,
    limit: float | int | None,
    simple_evaluate: SimpleEvaluate,
    selected_tasks: tuple[str, ...] | None = None,
    resume_dir: Path | None = None,
) -> ReasoningRunResult:
    resolved = resolve_reasoning_preset(preset)
    validate_reasoning_protocol(resolved)
    task_specs = select_task_specs(resolved, selected_tasks)
    task_results: dict[str, ReasoningTaskResult] = {}
    effective_task_seeds: dict[str, int] = {}
    seed_namespace = resolved.seed_namespace or resolved.name
    for spec in task_specs:
        payload = task_payload(spec)
        task_model = model_for_task(lm, spec)
        recovery_events_before = recovery_event_count(task_model)
        seed = task_seed(resolved.random_seed, resolved, spec)
        effective_task_seeds[spec.task] = seed
        if uses_request_local_sampling(spec):
            task_model = StatelessSamplingModel(
                task_model,
                SamplingSeedPlan(resolved.random_seed, seed_namespace, spec.task),
            )
        evaluate_kwargs: EvaluationArguments = {
            "model": task_model,
            "tasks": [payload],
            "num_fewshot": spec.num_fewshot,
            "batch_size": batch_size,
            "device": model_device(task_model),
            "limit": limit,
            "log_samples": False,
            "apply_chat_template": (
                resolved.apply_chat_template
                if spec.apply_chat_template is None
                else spec.apply_chat_template
            ),
            "random_seed": seed,
            "numpy_random_seed": seed,
            "torch_random_seed": seed,
            "fewshot_random_seed": seed,
        }
        gen_kwargs = generation_kwargs(spec)
        if gen_kwargs is not None:
            evaluate_kwargs["gen_kwargs"] = gen_kwargs
        if spec.fewshot_as_multiturn is not None:
            evaluate_kwargs["fewshot_as_multiturn"] = spec.fewshot_as_multiturn
        manager = task_manager(spec)
        if manager is not None:
            evaluate_kwargs["task_manager"] = manager
        if allows_unsafe_humaneval(resolved, spec):
            require_humaneval_isolation()
            evaluate_kwargs["confirm_run_unsafe_code"] = True
        if resume_dir is not None:
            cache_base = resume_dir / spec.task / "responses"
            cache_base.parent.mkdir(parents=True, exist_ok=True)
            evaluate_kwargs["use_cache"] = str(cache_base)
        cache_context = (
            install_resumable_lm_eval_cache()
            if resume_dir is not None
            else nullcontext()
        )
        with cache_context:
            raw = simple_evaluate(**evaluate_kwargs)
        if raw is None:
            raise ReasoningEvaluationError(spec.task, "lm-eval returned no result")
        metrics = extract_task_metrics(raw, spec.eval_task or spec.task)
        score = metrics.get(spec.primary_metric)
        task_results[spec.task] = {
            "num_fewshot": spec.num_fewshot,
            "protocol": spec.protocol,
            "primary_metric": spec.primary_metric,
            "score": round(score * 100.0, 4) if score is not None else None,
            "secondary_scores": {
                key: round(metrics[key] * 100.0, 4)
                for key in spec.secondary_metrics
                if key in metrics
            },
            "metrics": metrics,
            "generation_recovery_events": max(
                0,
                recovery_event_count(task_model) - recovery_events_before,
            ),
        }

    return {
        "preset": resolved.name,
        "apply_chat_template": resolved.apply_chat_template,
        "base_seed": resolved.random_seed,
        "seed_namespace": seed_namespace,
        "effective_task_seeds": effective_task_seeds,
        "tasks": task_results,
        "task_specs": [
            serialize_complete_spec(spec, effective_seed=effective_task_seeds[spec.task])
            for spec in task_specs
        ],
        "selected_tasks": [spec.task for spec in task_specs],
        "notes": list(resolved.notes),
    }


def evaluate_reasoning(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    *,
    preset: str | ReasoningPreset = ACCELERATOR_REASONING_V1.name,
    batch_size: str | int = "auto",
    max_batch_size: int = 32,
    limit: float | int | None = None,
    input_device: str | torch.device,
    output_device: str | torch.device | None = None,
    selected_tasks: tuple[str, ...] | None = None,
    resume_dir: Path | None = None,
    continuous_batching: ContinuousBatchingOptions | None = None,
) -> ReasoningRunResult:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    resolved = resolve_reasoning_preset(preset)
    validate_reasoning_protocol(resolved)
    task_specs = select_task_specs(resolved, selected_tasks)
    adapters: dict[tuple[int | None, bool], EvaluationModel] = {}
    task_models: dict[str, EvaluationModel] = {}
    for spec in task_specs:
        request_local_sampling = uses_request_local_sampling(spec)
        adapter_key = (spec.model_max_length, request_local_sampling)
        existing = adapters.get(adapter_key)
        if existing is not None:
            task_models[spec.task] = existing
            continue
        max_length = spec.model_max_length
        adapter_batch_size = 1 if request_local_sampling else batch_size
        adapter_class = ContinuousHFLM if continuous_batching is not None else HFLM
        adapter_kwargs = {}
        if continuous_batching is not None:
            adapter_kwargs["continuous_batching_options"] = continuous_batching
        if max_length is None:
            adapter = adapter_class(
                pretrained=model,
                tokenizer=tokenizer,
                batch_size=adapter_batch_size,
                device=str(input_device),
                max_batch_size=max_batch_size,
                **adapter_kwargs,
            )
        else:
            adapter = adapter_class(
                pretrained=model,
                tokenizer=tokenizer,
                batch_size=adapter_batch_size,
                device=str(input_device),
                max_batch_size=max_batch_size,
                max_length=max_length,
                **adapter_kwargs,
            )
        adapter = install_prefix_recovery(adapter)
        if output_device is not None and str(output_device) != str(input_device):
            adapter._device = output_device
        adapters[adapter_key] = adapter
        task_models[spec.task] = adapter
    with nemotron_generation_compat(model):
        return run_reasoning_tasks(
            lm=TaskModelPool(task_models),
            preset=resolved,
            batch_size=batch_size,
            limit=limit,
            simple_evaluate=lm_eval.simple_evaluate,
            selected_tasks=selected_tasks,
            resume_dir=resume_dir,
        )
