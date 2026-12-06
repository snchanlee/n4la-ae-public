"""Exact FP32 calibration samples with bounded resident memory.

Each entry owns a private raw file. Torch aliases retain the mmap object through
the storage buffer owner, so a replaced entry is retired only after every active
view is gone. No model, dataset or other input files are removed.
"""

import math
import mmap
import os
import tempfile
import threading
import uuid
import weakref
from collections.abc import MutableMapping
from pathlib import Path

import torch

_LOCK = threading.RLock()
_RETIRED = set()


class _Entry:
    def __init__(self, path, shape):
        self.path = path
        self.shape = tuple(shape)
        self.owners = 0
        self.mapping = None
        self.tensor = None

    def _mapping_gone(self, _reference):
        with _LOCK:
            self.mapping = None
            self.tensor = None
            self._maybe_remove()

    def _maybe_remove(self):
        if self.owners:
            return
        if self.mapping is not None and self.mapping() is not None:
            _RETIRED.add(self)
            return
        _RETIRED.discard(self)
        self.path.unlink(missing_ok=True)
        try:
            self.path.parent.rmdir()
        except OSError:
            pass  # Other owned entries or views still use this bank directory.

    def view(self):
        tensor = self.tensor() if self.tensor is not None else None
        if tensor is not None:
            return tensor
        mapped = self.mapping() if self.mapping is not None else None
        if mapped is None:
            fd = os.open(self.path, os.O_RDWR)
            try:
                mapped = mmap.mmap(fd, 0, access=mmap.ACCESS_WRITE)
            finally:
                os.close(fd)
            self.mapping = weakref.ref(mapped, self._mapping_gone)
        tensor = torch.frombuffer(
            mapped, dtype=torch.float32, count=math.prod(self.shape)
        ).reshape(self.shape)
        tensor._sms_disk_sample_entry = self
        self.tensor = weakref.ref(tensor)
        return tensor

    def release_pages(self):
        mapped = self.mapping() if self.mapping is not None else None
        if mapped is not None:
            mapped.flush()
            mapped.madvise(mmap.MADV_DONTNEED)
        fd = os.open(self.path, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


class DiskSampleBank(MutableMapping):
    """A tensor mapping preserving FP32 bytes, shape, order and live aliases."""

    def __init__(self, root=None):
        raw_root = root if root is not None else os.environ.get("SMS_SAMPLE_BANK_DIR")
        if not raw_root:
            raise RuntimeError(
                "Low-host pruning requires SMS_SAMPLE_BANK_DIR in private work storage"
            )
        if not hasattr(mmap.mmap, "madvise") or not hasattr(os, "posix_fadvise"):
            raise RuntimeError("Disk sample banks require Linux mmap/madvise/fadvise")
        base = Path(raw_root).expanduser().absolute()
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        info = base.lstat()
        if (
            base.is_symlink()
            or not base.is_dir()
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
        ):
            raise RuntimeError(
                "Sample-bank root must be a private owned directory (0700)"
            )
        self.root = Path(tempfile.mkdtemp(prefix="samples-", dir=base))
        self.entries = {}
        self.touched = set()
        self.closed = False

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        return iter(list(self.entries))

    def row_count(self, key):
        entry = self.entries.get(key)
        return entry.shape[0] if entry is not None else 0

    def __getitem__(self, key):
        with _LOCK:
            if self.closed:
                raise RuntimeError("Sample bank is closed")
            self.touched.add(key)
            return self.entries[key].view()

    def __setitem__(self, key, value):
        if (
            value.device.type != "cpu"
            or value.dtype != torch.float32
            or value.ndim != 2
            or not value.numel()
        ):
            raise ValueError(
                "Sample banks accept nonempty two-dimensional CPU FP32 tensors"
            )
        with _LOCK:
            if self.closed:
                raise RuntimeError("Sample bank is closed")
            entry = getattr(value, "_sms_disk_sample_entry", None)
            if (
                entry is None
                or tuple(value.shape) != entry.shape
                or value.data_ptr() != entry.view().data_ptr()
            ):
                path = self.root / (uuid.uuid4().hex + ".bin")
                contiguous = value.detach().contiguous()
                data = memoryview(contiguous.numpy()).cast("B")
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    offset = 0
                    while offset < len(data):
                        end = min(offset + (64 << 20), len(data))
                        while offset < end:
                            written = os.write(fd, data[offset:end])
                            if written <= 0:
                                raise OSError("Incomplete sample-bank write")
                            offset += written
                        os.fdatasync(fd)
                        os.posix_fadvise(fd, 0, offset, os.POSIX_FADV_DONTNEED)
                except BaseException:
                    os.close(fd)
                    path.unlink(missing_ok=True)
                    raise
                else:
                    os.close(fd)
                entry = _Entry(path, value.shape)
            entry.owners += 1
            previous = self.entries.get(key)
            self.entries[key] = entry
            self.touched.add(key)
            if previous is not None:
                previous.owners -= 1
                previous._maybe_remove()

    def __delitem__(self, key):
        with _LOCK:
            entry = self.entries.pop(key)
            self.touched.discard(key)
            entry.owners -= 1
            entry._maybe_remove()

    def release(self, key=None):
        """Call after CPU reads/GPU copies complete; keep file contents exact."""
        with _LOCK:
            keys = list(self.touched) if key is None else [key]
            for name in keys:
                entry = self.entries.get(name)
                if entry is not None:
                    entry.release_pages()
                self.touched.discard(name)

    def close(self):
        with _LOCK:
            if self.closed:
                return
            self.release()
            for key in list(self.entries):
                del self[key]
            self.closed = True
            try:
                self.root.rmdir()
            except OSError:
                pass  # Live aliases retain only their own entry files.

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass  # Process teardown may already have cleared module globals.
