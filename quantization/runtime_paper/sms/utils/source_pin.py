from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Final, Literal, TypeAlias

JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]
SourceKind: TypeAlias = Literal["model", "tokenizer"]
SOURCE_METADATA_FIELDS: Final[dict[SourceKind, tuple[str, str, str]]] = {
    "model": ("originating_repo", "model_revision", "config.json"),
    "tokenizer": ("tokenizer_repo", "tokenizer_revision", "tokenizer_config.json"),
}


@dataclass(frozen=True, slots=True)
class SourcePinError(RuntimeError):
    message: str

    def __str__(self) -> str:
        return self.message


def verify_local_snapshot_pin(
    root: Path,
    model_revision: str,
    tokenizer_revision: str,
) -> Path:
    verify_local_source_pin(root, model_revision, "model")
    verify_local_source_pin(root, tokenizer_revision, "tokenizer")
    return root.resolve()


def verify_local_source_pin(
    root: Path,
    expected_revision: str,
    source_kind: SourceKind,
) -> None:
    source = _read_json(root / "source_provenance.json")
    try:
        repo_key, revision_key, config_name = SOURCE_METADATA_FIELDS[source_kind]
    except KeyError:
        raise SourcePinError(f"unsupported source kind: {source_kind}") from None
    config_path = root / config_name
    repository = _required_str(source, repo_key, root)
    revision = _required_str(source, revision_key, root)
    if revision != expected_revision:
        raise SourcePinError(
            f"local {source_kind} revision mismatch for {root}: expected "
            f"{expected_revision}, got {revision}"
        )
    config = _read_json(config_path)
    _require_equal(config, "_name_or_path", repository, root, f"{source_kind} repository")
    _require_equal(config, "_commit_hash", revision, root, f"{source_kind} revision")
    if source_kind == "tokenizer":
        _verify_tokenizer_hashes(root, source, config)


def _verify_tokenizer_hashes(
    root: Path,
    source: JsonObject,
    tokenizer_config: JsonObject,
) -> None:
    tokenizer_file = _required_str(source, "tokenizer_file", root)
    tokenizer_path = (root / tokenizer_file).resolve()
    if root.resolve() not in tokenizer_path.parents or not tokenizer_path.is_file():
        raise SourcePinError(f"invalid tokenizer_file for {root}: {tokenizer_file}")
    expected_tokenizer = _required_str(source, "tokenizer_sha256", root)
    actual_tokenizer = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if actual_tokenizer != expected_tokenizer:
        raise SourcePinError(
            f"tokenizer SHA256 mismatch for {tokenizer_path}: expected "
            f"{expected_tokenizer}, got {actual_tokenizer}"
        )
    chat_template = tokenizer_config.get("chat_template")
    if not isinstance(chat_template, str) or not chat_template:
        raise SourcePinError(f"missing chat_template in {root / 'tokenizer_config.json'}")
    expected_chat = _required_str(source, "chat_template_sha256", root)
    actual_chat = hashlib.sha256(chat_template.encode("utf-8")).hexdigest()
    if actual_chat != expected_chat:
        raise SourcePinError(
            f"chat-template SHA256 mismatch for {root}: expected {expected_chat}, got {actual_chat}"
        )


def _read_json(path: Path) -> JsonObject:
    if not path.is_file():
        raise SourcePinError(f"missing required local source metadata: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SourcePinError(f"source metadata must be a JSON object: {path}")
    return data


def _required_str(data: JsonObject, key: str, root: Path) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise SourcePinError(f"missing {key!r} in {root / 'source_provenance.json'}")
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
        raise SourcePinError(
            f"local {label} mismatch for {root}: expected {expected}, got {actual}"
        )
