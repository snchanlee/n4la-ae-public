"""Short, private Unix-domain socket roots for vLLM RPC."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path

MAX_SOCKET_PATH_BYTES = 100


def short_ipc_directory(work, base=Path("/tmp")):
    """Create or verify a deterministic private IPC directory for one work tree."""
    work = Path(work).resolve()
    digest = hashlib.sha256(os.fsencode(str(work))).hexdigest()[:12]
    path = Path(base) / f"n4la-ipc-{os.getuid()}-{digest}"
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass

    try:
        metadata = path.lstat()
    except OSError as error:
        raise ValueError(f"Cannot inspect private IPC directory: {path}") from error
    if stat.S_ISLNK(metadata.st_mode):
        raise ValueError(f"Private IPC path must not be a symlink: {path}")
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"Private IPC path is not a directory: {path}")
    if metadata.st_uid != os.getuid():
        raise ValueError(f"Private IPC directory belongs to another user: {path}")
    if metadata.st_mode & 0o077:
        raise ValueError(f"Private IPC directory has group/world permissions: {path}")
    if not metadata.st_mode & stat.S_IWUSR or not os.access(path, os.W_OK | os.X_OK):
        raise ValueError(f"Private IPC directory is not writable: {path}")

    # vLLM appends '/' plus the 36-byte UUID generated for each IPC endpoint.
    maximum_endpoint = len(os.fsencode(path)) + 1 + 36
    if maximum_endpoint > MAX_SOCKET_PATH_BYTES:
        raise ValueError(
            f"Private IPC socket path would exceed {MAX_SOCKET_PATH_BYTES} bytes: {path}"
        )
    return path
