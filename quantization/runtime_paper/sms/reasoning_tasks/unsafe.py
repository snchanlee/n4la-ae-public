from __future__ import annotations

import os
import resource
from typing import Final

from .runtime import ReasoningEvaluationError

HUMANEVAL_ISOLATION_ENV: Final = "QEAMS_HUMANEVAL_ISOLATED_SUBPROCESS"


def _finite_soft_limit(kind: int) -> bool:
    soft, _hard = resource.getrlimit(kind)
    return soft > 0 and soft != resource.RLIM_INFINITY


def require_humaneval_isolation() -> None:
    isolated = os.environ.get(HUMANEVAL_ISOLATION_ENV) == "1"
    if isolated and _finite_soft_limit(resource.RLIMIT_CPU) and _finite_soft_limit(
        resource.RLIMIT_AS
    ):
        return
    raise ReasoningEvaluationError(
        "humaneval_64_instruct",
        f"requires {HUMANEVAL_ISOLATION_ENV}=1 with finite CPU and address-space limits",
    )
