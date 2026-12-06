"""Task selection and historical six-task accuracy summaries."""

import numpy as np

from ..utils import TASK_SUITES, TASKS


def _dedupe_preserve_order(items):
    out = []
    seen = set()
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def resolve_acc_tasks(acc_suite="base", acc_tasks=None):
    """Resolve lm-eval task names from a named suite or comma-separated list."""
    if acc_tasks:
        if isinstance(acc_tasks, str):
            tasks = [part.strip() for part in acc_tasks.split(",")]
        else:
            tasks = list(acc_tasks)
        tasks = [task for task in tasks if task]
        if not tasks:
            raise ValueError("--acc_tasks was provided but no task names were parsed")
        return _dedupe_preserve_order(tasks)

    if acc_suite not in TASK_SUITES:
        known = ", ".join(sorted(TASK_SUITES))
        raise ValueError(f"Unknown acc suite '{acc_suite}'. Known suites: {known}")
    return list(TASK_SUITES[acc_suite])


def _mean_acc(acc, tasks=None):
    if tasks is None:
        vals = list(acc.values())
    else:
        vals = [acc[task] for task in tasks if task in acc]
    return float(np.mean(vals)) if vals else 0.0


def _acc_summary(acc, selected_tasks):
    """Keep avg_acc as historical base AvgAcc when base tasks are present."""
    avg_base = _mean_acc(acc, TASKS)
    avg_selected = _mean_acc(acc)
    avg_acc = avg_base if avg_base else avg_selected
    return {
        "avg_acc": round(avg_acc, 2),
        "avg_acc_base": round(avg_base, 2) if avg_base else None,
        "avg_acc_selected": round(avg_selected, 2),
        "acc_tasks": list(selected_tasks),
    }
