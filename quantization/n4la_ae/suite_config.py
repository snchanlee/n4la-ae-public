"""Safe, allowlisted environment/JSON settings and optional terminal prompts."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

MODEL_PREFIXES = {"qwen3-8b": "QWEN", "nano9b": "NANO"}
GLOBAL_KEYS = {
    "CUDA_VISIBLE_DEVICES",
    "N4LA_TEXTS_DIR",
    "N4LA_OUTPUT_DIR",
    "N4LA_CALIBRATION_JSONL",
    "N4LA_NANO_MIXED_CALIBRATION_JSONL",
    "N4LA_WORKERS",
    "N4LA_BATCH_SIZE",
    "N4LA_MODELS",
    "N4LA_METHODS",
    "N4LA_RATIOS",
    "N4LA_GENERATE",
    "N4LA_QUICK_ACCURACY",
    "N4LA_QUICK_ACC_LIMIT",
    "N4LA_QUICK_PPL_WINDOWS",
    "N4LA_ALLOW_NETWORK",
    "N4LA_EAGER_CACHE",
    "N4LA_NO_HASH_MEMO",
}
MODEL_SUFFIXES = {
    "MODEL_DIR",
    "DENSE_MODEL_DIR",
    "NVFP4",
    "SPR_1_2",
    "SPR_1_4",
    "SPR_1_8",
    "SPR_1_16",
    "M2XFP_CACHE",
    "MSQA8_CACHE",
}
ALLOWED_KEYS = GLOBAL_KEYS | {
    f"N4LA_{prefix}_{suffix}"
    for prefix in MODEL_PREFIXES.values()
    for suffix in MODEL_SUFFIXES
}


def scalar(value):
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (str, int, float)):
        return str(value)
    raise ValueError("Configuration values must be strings, numbers or booleans")


def read_config(path):
    if path is None:
        return {}
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise ValueError("Configuration must be a flat JSON object")
    unknown = set(payload) - ALLOWED_KEYS
    if unknown:
        raise ValueError(
            "Unknown configuration setting(s): " + ", ".join(sorted(unknown))
        )
    return {key: scalar(value) for key, value in payload.items()}


class Settings:
    """Environment overrides a flat JSON file; only requested keys are persisted."""

    def __init__(self, config=None, environ=None, interactive=True, input_stream=None):
        self.values = dict(config or {})
        environ = os.environ if environ is None else environ
        self.values.update({k: environ[k] for k in ALLOWED_KEYS if k in environ})
        self.explicit = set(self.values)
        self.used = {}
        self.input_stream = sys.stdin if input_stream is None else input_stream
        self.interactive = interactive and self.input_stream.isatty()

    def get(self, key, default=None, *, required=False):
        if key not in ALLOWED_KEYS:
            raise ValueError("Unsupported setting: " + key)
        value = self.values.get(key, default)
        if (value is None or not str(value).strip()) and required:
            if self.interactive:
                print(f"{key}: ", end="", file=sys.stderr, flush=True)
                value = self.input_stream.readline().rstrip("\r\n")
                self.values[key] = value
                self.explicit.add(key)
            if value is None or not str(value).strip():
                raise ValueError("Missing required environment/config setting: " + key)
        if value is not None:
            value = str(value)
            self.used[key] = value
        return value

    def boolean(self, key, default=False):
        value = self.get(key, "1" if default else "0").lower()
        if value not in {"0", "1", "true", "false", "yes", "no"}:
            raise ValueError(key + " must be 0/1, true/false or yes/no")
        return value in {"1", "true", "yes"}

    def positive_int(self, key, default):
        try:
            value = int(self.get(key, str(default)))
        except ValueError as error:
            raise ValueError(key + " must be a positive integer") from error
        if value <= 0:
            raise ValueError(key + " must be a positive integer")
        return value

    def path(self, key):
        # Deliberately do not expand environment variables or execute shell text.
        return Path(self.get(key, required=True)).expanduser().resolve()


def save_config(path, settings):
    """Create a private settings file without replacing an existing file/symlink."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(
            {k: v for k, v in settings.used.items() if k in settings.explicit},
            stream,
            indent=2,
        )
        stream.write("\n")
