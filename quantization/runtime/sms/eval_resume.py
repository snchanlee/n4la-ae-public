from __future__ import annotations

import hashlib
import json
import os
from copy import copy
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Iterator, Protocol

from lm_eval.api.model import hash_args

_CACHE_METHODS: Final = frozenset(
    {"generate_until", "loglikelihood", "loglikelihood_rolling"}
)
_PPL_SCHEMA: Final = "qeams-ppl-resume-v1"


class _CacheHookTarget(Protocol):
    def add_partial(self, attr: str, req: Iterable, res) -> None: ...


class _CacheableLm(Protocol):
    def set_cache_hook(self, hook: _CacheHookTarget) -> None: ...


@dataclass(frozen=True, slots=True)
class ResumeCacheProtocolError(RuntimeError):
    detail: str

    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class PplResumeMismatchError(RuntimeError):
    path: Path
    detail: str

    def __str__(self) -> str:
        return f"{self.path}: {self.detail}"


@dataclass(frozen=True, slots=True)
class PplProgress:
    schema_version: str
    identity: str
    total_windows: int
    next_window: int
    nll: float
    n_tokens: int
    completed_batches: int


class _ResumeCacheHook:
    def __init__(self, owner: ResumableCachingLM) -> None:
        self._owner = owner

    def add_partial(self, attr: str, req: Iterable, res) -> None:
        self._owner.record_partial(attr, tuple(req), res)


class ResumableCachingLM:
    def __init__(self, lm: _CacheableLm, cache_db: str | Path) -> None:
        from sqlitedict import SqliteDict

        self.lm = lm
        self.cache_db = str(cache_db)
        Path(self.cache_db).parent.mkdir(parents=True, exist_ok=True)
        self.dbdict = SqliteDict(self.cache_db, autocommit=True)
        self._pending: dict[str, dict[str, deque[str]]] = {}
        lm.set_cache_hook(_ResumeCacheHook(self))

    def __getattr__(self, attr: str):
        delegate = getattr(self.lm, attr)
        if attr not in _CACHE_METHODS:
            return delegate

        def cached(requests):
            keys, repeat_indices = self._request_plan(attr, requests)
            missing = object()
            values = [self.dbdict.get(key, missing) for key in keys]
            remaining_requests = []
            for request, value, repeat_index in zip(
                requests, values, repeat_indices, strict=True
            ):
                if value is not missing:
                    continue
                resumed_request = copy(request)
                setattr(resumed_request, "_qeams_repeat_index", repeat_index)
                remaining_requests.append(resumed_request)
            remaining_keys = [
                key
                for key, value in zip(keys, values, strict=True)
                if value is missing
            ]
            if remaining_requests:
                self._prepare_partial_keys(attr, remaining_requests, remaining_keys)
                try:
                    generated = delegate(remaining_requests)
                finally:
                    self._pending.pop(attr, None)
                if len(generated) != len(remaining_requests):
                    raise ResumeCacheProtocolError(
                        f"{attr} returned {len(generated)} responses for "
                        f"{len(remaining_requests)} requests"
                    )
                for key, response in zip(remaining_keys, generated, strict=True):
                    if key not in self.dbdict:
                        self.dbdict[key] = response
                generated_iter = iter(generated)
            else:
                generated_iter = iter(())
            return [
                next(generated_iter) if value is missing else value
                for value in values
            ]

        return cached

    def _request_plan(self, attr: str, requests) -> tuple[list[str], list[int]]:
        occurrences: dict[tuple[str | None, int | None, int, str], int] = defaultdict(int)
        repeat_occurrences: dict[tuple[str | None, int | None, int], int] = defaultdict(int)
        keys: list[str] = []
        repeat_indices: list[int] = []
        for request in requests:
            args_hash = hash_args(attr, request.args)
            identity = (request.task_name, request.doc_id, request.idx, args_hash)
            occurrence = occurrences[identity]
            occurrences[identity] += 1
            repeat_identity = (request.task_name, request.doc_id, request.idx)
            repeat_indices.append(repeat_occurrences[repeat_identity])
            repeat_occurrences[repeat_identity] += 1
            keys.append(
                hash_args(
                    "qeams_resume_v1",
                    (
                        attr,
                        request.task_name,
                        request.doc_id,
                        request.idx,
                        occurrence,
                        request.args,
                    ),
                )
            )
        return keys, repeat_indices

    def _prepare_partial_keys(self, attr: str, requests, keys: list[str]) -> None:
        pending: dict[str, deque[str]] = defaultdict(deque)
        for request, key in zip(requests, keys, strict=True):
            pending[hash_args(attr, request.args)].append(key)
        self._pending[attr] = pending

    def record_partial(self, attr: str, req: tuple, response) -> None:
        pending = self._pending.get(attr)
        if pending is None:
            return
        base_key = hash_args(attr, req)
        candidates = pending.get(base_key)
        if not candidates:
            raise ResumeCacheProtocolError(
                f"received an unexpected {attr} partial response"
            )
        self.dbdict[candidates.popleft()] = response

    def close(self) -> None:
        self.dbdict.close()

    def __enter__(self) -> ResumableCachingLM:
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.close()


@contextmanager
def install_resumable_lm_eval_cache() -> Iterator[None]:
    import lm_eval.api.model

    original = lm_eval.api.model.CachingLM
    lm_eval.api.model.CachingLM = ResumableCachingLM
    try:
        yield
    finally:
        lm_eval.api.model.CachingLM = original


def load_ppl_progress(
    path: Path,
    *,
    identity: str,
    total_windows: int,
) -> PplProgress:
    if not path.exists():
        return PplProgress(
            schema_version=_PPL_SCHEMA,
            identity=identity,
            total_windows=total_windows,
            next_window=0,
            nll=0.0,
            n_tokens=0,
            completed_batches=0,
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    progress = PplProgress(**payload)
    if progress.schema_version != _PPL_SCHEMA:
        raise PplResumeMismatchError(path, "unsupported resume schema")
    if progress.identity != identity:
        raise PplResumeMismatchError(path, "evaluation identity changed")
    if progress.total_windows != total_windows:
        raise PplResumeMismatchError(path, "window count changed")
    if not 0 <= progress.next_window <= total_windows:
        raise PplResumeMismatchError(path, "next window is out of range")
    return progress


def record_ppl_batch(
    path: Path,
    progress: PplProgress,
    *,
    next_window: int,
    nll_delta: float,
    token_delta: int,
) -> PplProgress:
    updated = PplProgress(
        schema_version=progress.schema_version,
        identity=progress.identity,
        total_windows=progress.total_windows,
        next_window=next_window,
        nll=progress.nll + nll_delta,
        n_tokens=progress.n_tokens + token_delta,
        completed_batches=progress.completed_batches + 1,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(asdict(updated), sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return updated


def ppl_identity(
    base: str,
    texts: Sequence[str],
    *,
    max_length: int,
    stride: int,
    max_iters: int | None,
) -> str:
    digest = hashlib.sha256()
    digest.update(base.encode("utf-8"))
    digest.update(f"\0{max_length}\0{stride}\0{max_iters}\0".encode("ascii"))
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()
