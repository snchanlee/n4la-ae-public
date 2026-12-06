"""Shared evaluation flags and checks against per-document harness evidence."""

from .common import read, require

COUNTS = dict(
    arc_easy=2376,
    arc_challenge=1172,
    hellaswag=10042,
    winogrande=1267,
    piqa=1838,
    boolq=3270,
)


def evaluation_flags(p, out, external=False):
    args = [
        "--c4",
        "--c4_samples",
        "2048",
        "--ppl_batch",
        "auto",
        "--ppl_max_batch_size",
        str(p["batch_size"]),
        "--eval_text_cache_dir",
        p["texts"],
        "--eval_resume_dir",
        str(out / "eval_resume"),
    ]
    if external:
        args += ["--wiki"]
    if p["accuracy"]:
        args += [
            "--acc_suite",
            "base",
            "--acc_tasks",
            ",".join(COUNTS),
            "--acc_batch",
            "auto",
            "--acc_max_batch_size",
            str(p["batch_size"]),
        ]
        if external:
            args += ["--acc"]
        else:
            args += ["--acc_num_fewshot", "0"]
        if p["acc_limit"] is not None:
            args += ["--acc_limit", str(p["acc_limit"])]
    elif not external:
        args += ["--skip_acc"]
    if p["ppl_windows"] is not None:
        args += [
            "--ppl_iters",
            str(p["ppl_windows"]),
            "--c4_ppl_iters",
            str(p["ppl_windows"]),
        ]
    return args


def accuracy_validation(path, metrics, limited):
    cap = read(path)
    result = cap["result"]
    require(set(result["samples"]) == set(COUNTS), "Accuracy task set differs")
    scores = {}
    for task, n in COUNTS.items():
        rows = result["samples"][task]
        require(
            rows and len({x["doc_id"] for x in rows}) == len(rows),
            "Missing or duplicate scored documents",
        )
        if not limited:
            require(
                len(rows) == n and {x["doc_id"] for x in rows} == set(range(n)),
                "Incomplete official document set",
            )
        require(
            all(x["filter"] == "none" and float(x["acc"]) in (0, 1) for x in rows),
            "Unsupported scoring filter",
        )
        value = sum(float(x["acc"]) for x in rows) / len(rows)
        require(
            abs(value - result["results"][task]["acc,none"]) < 1e-12,
            "Scored samples disagree with task aggregate",
        )
        scores[task] = round(100 * value, 2)
    require(
        metrics["acc"] == scores
        and metrics["avg_acc"] == round(sum(scores.values()) / 6, 2),
        "Six-task mean differs from raw samples",
    )
    return dict(
        status="PASS",
        documents=sum(len(x) for x in result["samples"].values()),
        task_scores=scores,
        limited=limited,
    )
