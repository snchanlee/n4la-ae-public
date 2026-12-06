"""Create controlled, response-free Table III requests from pinned HF datasets.

These prompts are a new, explicit protocol, not recovered historical paper inputs.
Dataset transport belongs to bootstrap_assets; this module never chooses a
revision or downloads a tokenizer implicitly.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from .reasoning_inputs import read_requests

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "math500": (None, "test"),
    "aime24": (None, "train"),
    "mmlu": ("all", "test"),
    "gsm8k": ("main", "test"),
    "gpqa_diamond": ("gpqa_diamond", "train"),
}
PROTOCOL = "n4la-controlled-hf-prompts-v1"


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def _seed(*values):
    return int(_digest(values)[:8], 16)


def _text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Dataset is missing a nonempty text field: " + key)
    return value.strip()


def _gold(row, key="answer"):
    value = row.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (str, int))
        or not str(value).strip()
    ):
        raise ValueError("Dataset has an invalid answer field: " + key)
    return str(value).strip()


def _mmlu_question(row, *, solved=False):
    choices = row.get("choices")
    if (
        not isinstance(choices, (list, tuple))
        or len(choices) != 4
        or not all(isinstance(value, str) and value.strip() for value in choices)
    ):
        raise ValueError("MMLU requires exactly four choices")
    answer = row.get("answer")
    if isinstance(answer, bool) or not isinstance(answer, int) or not 0 <= answer < 4:
        raise ValueError("MMLU answer must be an integer index 0..3")
    prompt = _text(row, "question") + "\n"
    prompt += "\n".join(
        f"{letter}. {choice.strip()}" for letter, choice in zip("ABCD", choices)
    )
    return prompt + "\nAnswer:" + (" " + "ABCD"[answer] + "\n\n" if solved else "")


def _chat(tokenizer, content):
    result = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not isinstance(result, str) or not result.strip():
        raise ValueError("Tokenizer did not return a rendered chat prompt")
    return result


def _tokenizer_identity(directory):
    directory = Path(directory)
    files = {}
    for name in (
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
    ):
        path = directory / name
        if path.is_file():
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not files:
        raise ValueError("Tokenizer directory has no local tokenizer/config files")
    return files


def prepare_reasoning_tasks(
    output: Path,
    tokenizer_dir: Path,
    tasks: list,
    profile: str,
    quick_limit: int,
    dataset_loader,
    *,
    tokenizer=None,
):
    """Freeze HF inputs atomically; loader(key,config,split)->(rows,revision).

    ``tokenizer`` is an optional test injection. Production loads a local-only
    AutoTokenizer. Existing output is reused only when its complete identity and
    every request-file SHA match. No responses or model weights are generated.
    """
    if (
        profile not in {"quick", "full"}
        or not tasks
        or len(tasks) != len(set(tasks))
        or set(tasks) - set(DATASETS)
    ):
        raise ValueError("Invalid profile/task selection")
    if (
        isinstance(quick_limit, bool)
        or not isinstance(quick_limit, int)
        or quick_limit < 1
    ):
        raise ValueError("quick_limit must be a positive integer")
    registered = json.loads((ROOT / "recipes/reasoning_profiles.json").read_text())
    tokenizer_files = _tokenizer_identity(tokenizer_dir)
    if tokenizer is None and set(tasks) != {"mmlu"}:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_dir), local_files_only=True, trust_remote_code=False
        )
    loaded = {}
    revisions = {}
    row_hashes = {}

    def load(task, config, split):
        key = (task, config, split)
        if key not in loaded:
            result = dataset_loader(task, config, split)
            if not isinstance(result, tuple) or len(result) != 2:
                raise ValueError(
                    "dataset_loader must return (iterable_rows, resolved_revision)"
                )
            rows, revision = result
            if (
                not isinstance(revision, str)
                or not revision.strip()
                or revision in {"main", "master", "latest"}
            ):
                raise ValueError(
                    "Dataset loader must supply a resolved immutable revision"
                )
            rows = [dict(row) for row in rows]
            if not rows:
                raise ValueError("Empty dataset: " + str(key))
            loaded[key] = rows
            revisions["/".join(str(part) for part in key)] = revision
            row_hashes["/".join(str(part) for part in key)] = _digest(rows)
        return loaded[key]

    data = {}
    training = {}
    for task in tasks:
        config, split = DATASETS[task]
        rows = load(task, config, split)
        expected = registered["tasks"][task]["questions"]
        if profile == "full" and len(rows) != expected:
            raise ValueError(
                f"Full {task} requires exactly {expected} questions; source has {len(rows)}"
            )
        data[task] = rows if profile == "full" else rows[:quick_limit]
        if task == "gsm8k":
            training[task] = load(task, config, "train")
            if len(training[task]) < 5:
                raise ValueError("GSM8K requires at least five training exemplars")
        if task == "mmlu":
            by_subject = defaultdict(list)
            for number, row in enumerate(load(task, config, "dev")):
                subject = _text(row, "subject")
                by_subject[subject].append((f"dev:{subject}:{number}", row))
            training[task] = by_subject
            for row in data[task]:
                if len(by_subject[_text(row, "subject")]) != 5:
                    raise ValueError(
                        "Each selected MMLU subject requires exactly five dev examples"
                    )
    renderer_versions = {"python": sys.version}
    for package in ("transformers", "tokenizers", "jinja2"):
        try:
            renderer_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            renderer_versions[package] = "not-installed"
    identity = {
        "renderer_versions": renderer_versions,
        "protocol": PROTOCOL,
        "profile": profile,
        "tasks": tasks,
        "quick_limit": quick_limit,
        "dataset_revisions": revisions,
        "source_rows_sha256": row_hashes,
        "tokenizer_files": tokenizer_files,
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "registered_profile_sha256": _digest(registered),
    }
    identity_hash = _digest(identity)
    output = Path(output).resolve()
    if output.exists():
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest.get("bootstrap_identity_sha256") != identity_hash:
            raise ValueError(
                "Frozen task identity changed; choose a new output directory"
            )
        for task in tasks:
            expected = manifest["tasks"][task]["sha256"]
            if (
                hashlib.sha256((output / (task + ".jsonl")).read_bytes()).hexdigest()
                != expected
            ):
                raise ValueError("Frozen task file hash changed: " + task)
        read_requests(output, tasks, registered, profile, quick_limit, 1)
        return output
    manifest = {
        "schema_version": 1,
        "historical_paper_identity_established": False,
        "historical_prompt_and_seed_identity_established": False,
        "protocol": PROTOCOL,
        "bootstrap_identity_sha256": identity_hash,
        "bootstrap_identity": identity,
        "tasks": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="." + output.name + ".", dir=output.parent
    ) as temporary:
        stage = Path(temporary)
        for task in tasks:
            spec = registered["tasks"][task]
            repeats = spec["repeats"] if profile == "full" else 1
            destination = stage / (task + ".jsonl")
            with destination.open("w", encoding="utf-8") as stream:
                for number, source in enumerate(data[task]):
                    seen_fewshot = set()
                    for repeat in range(repeats):
                        row = {
                            "question_id": number,
                            "repeat": repeat,
                            "seed": (_seed(PROTOCOL, task, number) + repeat) % 2**32,
                        }
                        if task == "mmlu":
                            subject = _text(source, "subject")
                            exemplars = training[task][subject]
                            intro = (
                                "The following are multiple choice questions (with answers) about "
                                + subject.replace("_", " ")
                                + ".\n\n"
                            )
                            prompt = (
                                intro
                                + "".join(
                                    _mmlu_question(example, solved=True)
                                    for _, example in exemplars
                                )
                                + _mmlu_question(source)
                            )
                            row.update(
                                gold="ABCD"[source["answer"]],
                                choices=[" A", " B", " C", " D"],
                                fewshot_ids=[key for key, _ in exemplars],
                                fewshot_seed=_seed(PROTOCOL, task, subject),
                            )
                        elif task == "gsm8k":
                            fewshot_seed = _seed(PROTOCOL, task, number, repeat)
                            while True:
                                indices = random.Random(fewshot_seed).sample(
                                    range(len(training[task])), 5
                                )
                                selection = tuple(indices)
                                if selection not in seen_fewshot:
                                    seen_fewshot.add(selection)
                                    break
                                fewshot_seed = (fewshot_seed + 1) % 2**32
                            examples = "\n\n".join(
                                "Question: "
                                + _text(training[task][index], "question")
                                + "\nAnswer: "
                                + _text(training[task][index], "answer")
                                for index in indices
                            )
                            prompt = _chat(
                                tokenizer,
                                examples
                                + "\n\nQuestion: "
                                + _text(source, "question")
                                + "\nAnswer:",
                            )
                            answer = _text(source, "answer")
                            if "####" not in answer:
                                raise ValueError(
                                    "GSM8K answer is missing its final #### delimiter"
                                )
                            row.update(
                                gold=answer.rsplit("####", 1)[1].strip(),
                                fewshot_ids=[f"train:{index}" for index in indices],
                                fewshot_seed=fewshot_seed,
                            )
                        elif task == "gpqa_diamond":
                            correct = _text(source, "Correct Answer")
                            answers = [correct] + [
                                _text(source, "Incorrect Answer " + str(index))
                                for index in range(1, 4)
                            ]
                            # One frozen permutation per question; decoding repeats
                            # share the exact question and option layout.
                            ordering = list(range(4))
                            random.Random(
                                _seed(PROTOCOL, task, number, "options")
                            ).shuffle(ordering)
                            choices = "\n".join(
                                f"({letter}) {answers[index]}"
                                for letter, index in zip("ABCD", ordering)
                            )
                            prompt = _chat(
                                tokenizer,
                                _text(source, "Question")
                                + "\n\n"
                                + choices
                                + "\n\nExplain your reasoning and give the final answer as (A), (B), (C), or (D).",
                            )
                            row.update(
                                gold="ABCD"[ordering.index(0)],
                                option_permutation=ordering,
                            )
                        else:
                            prompt = _chat(
                                tokenizer,
                                _text(source, "problem")
                                + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
                            )
                            row["gold"] = _gold(source)
                        row["prompt"] = prompt
                        row["prompt_hash"] = hashlib.sha256(prompt.encode()).hexdigest()
                        stream.write(
                            json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
                        )
            config, split = DATASETS[task]
            manifest["tasks"][task] = {
                "dataset_revision": revisions[
                    "/".join(str(part) for part in (task, config, split))
                ],
                "split": split,
                "prompt_source": PROTOCOL,
                "scorer": spec["scorer"],
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "questions": len(data[task]),
                "repeats": repeats,
            }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n"
        )
        read_requests(stage, tasks, registered, profile, quick_limit, 1)
        os.rename(stage, output)
    return output
