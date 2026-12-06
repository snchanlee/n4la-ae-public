from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Protocol, TypeAlias

from . import __version__

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class SnapshotMetadataError(RuntimeError):
    message: str

    def __str__(self) -> str:
        return self.message


@dataclass(frozen=True, slots=True)
class TokenizerHashRecord:
    tokenizer_sha256: str
    chat_template_sha256: str

    def as_dict(self) -> dict[str, str]:
        return {
            "tokenizer_sha256": self.tokenizer_sha256,
            "chat_template_sha256": self.chat_template_sha256,
        }


class TokenizerLike(Protocol):
    def get_vocab(self) -> Mapping[str, int]: ...


@dataclass(frozen=True, slots=True)
class CommandGpuQuery:
    visible_devices_command: tuple[str, ...] | None = None
    logical_uuid_command: tuple[str, ...] | None = None

    def visible_devices(self) -> str | None:
        if self.visible_devices_command:
            return _run_command(self.visible_devices_command)
        return os.environ.get("CUDA_VISIBLE_DEVICES")

    def logical_cuda_0_uuid(self) -> str:
        if self.logical_uuid_command:
            return _run_command(self.logical_uuid_command)
        return _run_command((
            sys.executable,
            "-c",
            "import torch; print(torch.cuda.get_device_properties(0).uuid)",
        ))


@dataclass(frozen=True, slots=True)
class LocalSnapshotMetadata:
    path: str | None
    originating_repo: str | None
    originating_revision: str | None
    tokenizer_repo: str | None
    tokenizer_revision: str | None
    tokenizer_hashes: TokenizerHashRecord | None


def local_snapshot_metadata(model_id: str) -> LocalSnapshotMetadata:
    root = Path(model_id)
    if not root.exists():
        return LocalSnapshotMetadata(None, None, None, None, None, None)
    if not root.is_dir():
        raise SnapshotMetadataError(f"local snapshot is not a directory: {root}")
    source = _read_required_json(root / "source_provenance.json")
    model_config = _read_required_json(root / "config.json")
    tokenizer_config = _read_required_json(root / "tokenizer_config.json")
    repo = _required_str(source, "originating_repo", root)
    model_revision = _required_str(source, "model_revision", root)
    tokenizer_repo = _required_str(source, "tokenizer_repo", root)
    tokenizer_revision = _required_str(source, "tokenizer_revision", root)
    tokenizer_file = _required_str(source, "tokenizer_file", root)
    expected_tokenizer_sha = _required_str(source, "tokenizer_sha256", root)
    expected_chat_sha = _required_str(source, "chat_template_sha256", root)
    _require_equal(model_config, "_name_or_path", repo, root, "model repository")
    _require_equal(model_config, "_commit_hash", model_revision, root, "model revision")
    _require_equal(tokenizer_config, "_name_or_path", tokenizer_repo, root, "tokenizer repository")
    _require_equal(
        tokenizer_config,
        "_commit_hash",
        tokenizer_revision,
        root,
        "tokenizer revision",
    )
    tokenizer_path = _snapshot_file(root, tokenizer_file)
    actual_tokenizer_sha = sha256_file(tokenizer_path)
    if actual_tokenizer_sha != expected_tokenizer_sha:
        raise SnapshotMetadataError(
            f"tokenizer SHA256 mismatch for {tokenizer_path}: expected "
            f"{expected_tokenizer_sha}, got {actual_tokenizer_sha}"
        )
    chat_template = tokenizer_config.get("chat_template")
    if not isinstance(chat_template, str) or not chat_template:
        raise SnapshotMetadataError(f"missing chat_template in {root / 'tokenizer_config.json'}")
    actual_chat_sha = sha256_text(chat_template)
    if actual_chat_sha != expected_chat_sha:
        raise SnapshotMetadataError(
            f"chat-template SHA256 mismatch for {root}: expected "
            f"{expected_chat_sha}, got {actual_chat_sha}"
        )
    return LocalSnapshotMetadata(
        str(root.resolve()),
        repo,
        model_revision,
        tokenizer_repo,
        tokenizer_revision,
        TokenizerHashRecord(actual_tokenizer_sha, actual_chat_sha),
    )


def tokenizer_hashes(tokenizer: TokenizerLike) -> TokenizerHashRecord:
    chat_template = getattr(tokenizer, "chat_template", None)
    if not isinstance(chat_template, str) or not chat_template:
        raise SnapshotMetadataError("loaded tokenizer has no chat template")
    init_kwargs = getattr(tokenizer, "init_kwargs", {})
    tokenizer_file = init_kwargs.get("tokenizer_file") if isinstance(init_kwargs, dict) else None
    if isinstance(tokenizer_file, str) and Path(tokenizer_file).is_file():
        tokenizer_sha = sha256_file(Path(tokenizer_file))
    else:
        vocab = tokenizer.get_vocab()
        tokenizer_sha = sha256_text(
            json.dumps(dict(vocab), sort_keys=True, separators=(",", ":"))
        )
    return TokenizerHashRecord(tokenizer_sha, sha256_text(chat_template))


def package_git_metadata() -> JsonObject:
    commit = _git(["rev-parse", "HEAD"])
    status = _git(["status", "--short"])
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    return {
        "unified_quant_eval_version": __version__,
        "package_versions": {
            name: _package_version(name)
            for name in ("torch", "transformers", "huggingface-hub", "safetensors")
        },
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": bool(status),
        "git_status_short": status,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _read_required_json(path: Path) -> JsonObject:
    if not path.is_file():
        raise SnapshotMetadataError(f"missing required snapshot metadata: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SnapshotMetadataError(f"snapshot metadata must be a JSON object: {path}")
    return data


def _required_str(data: JsonObject, key: str, root: Path) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise SnapshotMetadataError(f"missing {key!r} in {root / 'source_provenance.json'}")
    return value


def _require_equal(
    data: JsonObject,
    key: str,
    expected: str,
    root: Path,
    label: str,
) -> None:
    actual = data.get(key)
    if actual != expected:
        raise SnapshotMetadataError(
            f"local snapshot {label} mismatch for {root}: expected {expected}, got {actual}"
        )


def _snapshot_file(root: Path, relative_name: str) -> Path:
    resolved_root = root.resolve()
    resolved_file = (root / relative_name).resolve()
    if resolved_root not in resolved_file.parents or not resolved_file.is_file():
        raise SnapshotMetadataError(f"invalid tokenizer_file in {root}: {relative_name}")
    return resolved_file


def _run_command(command: Sequence[str]) -> str:
    result = subprocess.run(
        command,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git(args: list[str]) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()
