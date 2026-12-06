from __future__ import annotations

import math
import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from tqdm.auto import tqdm

from sms.eval_resume import (
    install_resumable_lm_eval_cache,
    load_ppl_progress,
    ppl_identity,
    record_ppl_batch,
)

from .modeling import get_input_device, get_output_device


BASE_ACC_TASKS = ["arc_easy", "arc_challenge", "hellaswag", "winogrande", "piqa", "boolq"]
TASK_SUITES = {
    "base": BASE_ACC_TASKS,
    "qa": ["openbookqa", "sciq", "race", "commonsense_qa"],
    "mmlu": ["mmlu"],
    "truthfulqa": ["truthfulqa_mc2"],
    "popular": BASE_ACC_TASKS + ["openbookqa", "sciq", "race", "commonsense_qa", "mmlu", "truthfulqa_mc2"],
}


def resolve_tasks(suite: str, tasks: str | Sequence[str] | None = None) -> list[str]:
    if tasks:
        if isinstance(tasks, str):
            out = [x.strip() for x in tasks.split(",") if x.strip()]
        else:
            out = [str(x).strip() for x in tasks if str(x).strip()]
        if not out:
            raise ValueError("No tasks parsed from --acc_tasks")
        return list(dict.fromkeys(out))
    if suite not in TASK_SUITES:
        raise ValueError(f"Unknown acc suite {suite!r}; known={sorted(TASK_SUITES)}")
    return list(TASK_SUITES[suite])


def acc_summary(acc: dict[str, float], selected_tasks: Sequence[str]) -> dict:
    base_vals = [acc[t] for t in BASE_ACC_TASKS if t in acc]
    selected_vals = list(acc.values())
    avg_base = float(np.mean(base_vals)) if base_vals else 0.0
    avg_selected = float(np.mean(selected_vals)) if selected_vals else 0.0
    return {
        "avg_acc": round(avg_base if avg_base else avg_selected, 2),
        "avg_acc_base": round(avg_base, 2) if avg_base else None,
        "avg_acc_selected": round(avg_selected, 2),
        "acc_tasks": list(selected_tasks),
    }


def _load_wikitext_texts() -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    return [x["text"] for x in ds if x.get("text", "").strip()]


def _cache_root(cache_dir: str | os.PathLike | None = None) -> Path:
    root = cache_dir or os.environ.get("UQE_EVAL_TEXT_CACHE_DIR")
    if root:
        return Path(root)
    return Path("Baselines/results/eval_text_cache")


def _read_text_cache(path: Path, n_samples: int | None = None) -> list[str] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        texts = payload["texts"] if isinstance(payload, dict) else payload
        if n_samples is not None and len(texts) < n_samples:
            return None
        return [str(x) for x in texts[:n_samples]]
    except Exception:
        return None


def _write_text_cache(path: Path, texts: Sequence[str], *, dataset: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump({"dataset": dataset, "texts": list(texts)}, f)
    tmp.replace(path)


def _load_c4_texts(n_samples: int = 2048, *, cache_dir: str | os.PathLike | None = None) -> list[str]:
    from datasets import load_dataset

    cache_path = _cache_root(cache_dir) / f"c4_validation_first_{n_samples}.json"
    cached = _read_text_cache(cache_path, n_samples)
    if cached is not None:
        return cached

    ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    out = []
    iterator = iter(ds)
    try:
        for row in iterator:
            text = row.get("text", "")
            if text.strip():
                out.append(text)
            if len(out) >= n_samples:
                break
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()
    _write_text_cache(cache_path, out, dataset="allenai/c4 validation")
    return out


def load_eval_texts(dataset: str, *, c4_samples: int = 2048, cache_dir: str | os.PathLike | None = None) -> list[str]:
    if dataset == "wikitext":
        cache_path = _cache_root(cache_dir) / "wikitext2_raw_test.json"
        cached = _read_text_cache(cache_path)
        if cached is not None:
            return cached
        texts = _load_wikitext_texts()
        _write_text_cache(cache_path, texts, dataset="wikitext-2-raw-v1 test")
        return texts
    if dataset == "c4":
        return _load_c4_texts(c4_samples, cache_dir=cache_dir)
    raise ValueError(f"Unknown PPL dataset: {dataset}")


def _windows(seq_len: int, max_length: int, stride: int, max_iters: int | None):
    out = []
    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - begin if begin == 0 else end - (begin + max_length - stride)
        if trg_len <= 0:
            continue
        out.append((begin, end, trg_len))
        if end == seq_len:
            break
        if max_iters is not None and len(out) >= max_iters:
            break
    return out


def _make_batch(ids, windows, pad_token_id):
    max_len = max(end - begin for begin, end, _ in windows)
    input_ids = torch.full((len(windows), max_len), pad_token_id, dtype=ids.dtype, device=ids.device)
    attention_mask = torch.zeros_like(input_ids)
    labels = torch.full_like(input_ids, -100)
    target_tokens = 0
    for i, (begin, end, trg_len) in enumerate(windows):
        chunk = ids[:, begin:end].squeeze(0)
        length = chunk.numel()
        input_ids[i, :length] = chunk
        attention_mask[i, :length] = 1
        labels[i, :length] = chunk
        labels[i, : length - trg_len] = -100
        target_tokens += trg_len
    return input_ids, attention_mask, labels, target_tokens


def _clear_cuda():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def _probe_batch(model, ids, windows, pad_token_id, max_batch: int) -> int:
    for batch in [max_batch, 16, 8, 4, 2, 1]:
        if batch > max_batch:
            continue
        try:
            sample = windows[:batch]
            input_ids, attention_mask, labels, _ = _make_batch(ids, sample, pad_token_id)
            out = model(input_ids, attention_mask=attention_mask, labels=labels)
            del out, input_ids, attention_mask, labels
            _clear_cuda()
            return batch
        except Exception as exc:
            if "out of memory" not in str(exc).lower():
                raise
            _clear_cuda()
    return 1


@torch.no_grad()
def eval_ppl(
    model,
    tokenizer,
    texts: Sequence[str],
    *,
    max_length: int = 2048,
    stride: int = 512,
    max_iters: int | None = None,
    batch_size: str | int = "auto",
    max_batch_size: int = 16,
    resume_path: str | os.PathLike | None = None,
    resume_identity: str = "",
) -> float:
    dev = get_input_device(model)
    ids = tokenizer("\n\n".join(texts), return_tensors="pt").input_ids.to(dev)
    windows = _windows(ids.size(1), max_length, stride, max_iters)
    if not windows:
        raise ValueError("No PPL windows generated")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None:
        pad = 0
    if batch_size == "auto":
        batch = _probe_batch(model, ids, windows, pad, max_batch_size)
    else:
        batch = int(batch_size)
    journal_path = Path(resume_path) if resume_path is not None else None
    identity = ppl_identity(
        resume_identity,
        texts,
        max_length=max_length,
        stride=stride,
        max_iters=max_iters,
    )
    saved = load_ppl_progress(
        journal_path,
        identity=identity,
        total_windows=len(windows),
    ) if journal_path is not None else None
    nll = saved.nll if saved is not None else 0.0
    n_tokens = saved.n_tokens if saved is not None else 0
    pos = saved.next_window if saved is not None else 0
    progress = tqdm(total=len(windows), initial=pos, desc=f"PPL bsz={batch}")
    try:
        while pos < len(windows):
            cur = windows[pos : pos + batch]
            next_pos = pos + len(cur)
            input_ids, attention_mask, labels, target_tokens = _make_batch(ids, cur, pad)
            out = model(input_ids, attention_mask=attention_mask, labels=labels)
            nll_delta = float(out.loss.item()) * target_tokens
            nll += nll_delta
            n_tokens += target_tokens
            del out, input_ids, attention_mask, labels
            progress.update(len(cur))
            if journal_path is not None and saved is not None:
                saved = record_ppl_batch(
                    journal_path,
                    saved,
                    next_window=next_pos,
                    nll_delta=nll_delta,
                    token_delta=target_tokens,
                )
            pos = next_pos
    finally:
        progress.close()
    return float(math.exp(nll / n_tokens))


def _extract_score(metrics: dict):
    for key in (
        "acc,none",
        "acc_norm,none",
        "exact_match,none",
        "exact_match,strict-match",
        "exact_match,flexible-extract",
        "mc2,none",
    ):
        if key in metrics:
            return metrics[key]
    return None


def eval_acc(
    model,
    tokenizer,
    *,
    suite: str = "base",
    tasks=None,
    batch_size="auto",
    limit=None,
    max_batch_size=16,
    resume_dir: str | os.PathLike | None = None,
):
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    selected = resolve_tasks(suite, tasks)
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        device=str(get_input_device(model)),
        max_batch_size=max_batch_size,
    )
    if len({str(p.device) for p in model.parameters() if p.device.type == "cuda"}) > 1:
        lm._device = get_output_device(model)
    cache_base = Path(resume_dir) / "responses" if resume_dir is not None else None
    if cache_base is not None:
        cache_base.parent.mkdir(parents=True, exist_ok=True)
    cache_context = (
        install_resumable_lm_eval_cache()
        if cache_base is not None
        else nullcontext()
    )
    with cache_context:
        result = lm_eval.simple_evaluate(
            model=lm,
            tasks=selected,
            num_fewshot=0,
            batch_size=batch_size,
            device=str(lm.device),
            limit=limit,
            use_cache=str(cache_base) if cache_base is not None else None,
        )
    acc = {}
    for task, metrics in result["results"].items():
        score = _extract_score(metrics)
        if score is not None:
            acc[task] = round(float(score) * 100, 2)
    return acc, acc_summary(acc, selected)
