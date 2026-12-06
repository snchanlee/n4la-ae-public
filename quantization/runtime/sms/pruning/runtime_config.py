"""Environment-backed runtime knobs recorded in pruning receipts."""

import os


def _env_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return float(value)


def _env_str(name, default=""):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip()


def _sms_runtime_config():
    """Runtime knobs that historically came from env vars; record explicitly."""
    return {
        "fp8_final_reround": _env_bool("SMS_FP8_FINAL_REROUND", False),
        "hoss_max_mult": _env_float("SMS_HOSS_MAX_MULT", 1.0),
        "hoss_extra_step": _env_float("SMS_HOSS_EXTRA_STEP", 0.05),
        "nvfp4_hoss_fast": _env_bool("NVFP4_HOSS_FAST", False),
    }
