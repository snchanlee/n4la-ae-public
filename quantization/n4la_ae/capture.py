"""Retain the complete official six-task harness return without changing options."""

import json
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def capture_accuracy(path):
    import lm_eval
    from lm_eval.utils import handle_non_serializable

    original = lm_eval.simple_evaluate

    def captured(*args, **kwargs):
        result = original(*args, **kwargs)
        assert result is not None
        payload = {
            "status": "complete",
            "finished_unix": time.time(),
            "invocation": {k: v for k, v in kwargs.items() if k != "model"},
            "result": result,
            "purpose": "Retain original harness result, samples and denominators; no options changed",
        }
        target = Path(path)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, default=handle_non_serializable)
            + "\n"
        )
        temporary.replace(target)
        return result

    lm_eval.simple_evaluate = captured
    try:
        yield
    finally:
        lm_eval.simple_evaluate = original
