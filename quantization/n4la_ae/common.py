"""Shared JSON receipts, package location and explicit contract failures."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def write(p, x):
    q = p.with_suffix(p.suffix + ".tmp")
    q.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")
    q.replace(p)


def require(x, m):
    if not x:
        raise ValueError(m)


def private_json(path, value):
    """Atomically save metadata with restrictive permissions."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)
    path.chmod(0o600)
