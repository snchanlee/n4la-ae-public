from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Protocol

from .provenance_runtime import (
    CommandGpuQuery,
    JsonObject,
    JsonValue,
    LocalSnapshotMetadata,
    SnapshotMetadataError,
    TokenizerLike,
    local_snapshot_metadata,
    package_git_metadata,
    sha256_file,
    tokenizer_hashes,
)

SourceRole = Literal["bf16", "nvfp4"]
SOURCE_ROLES: Final[dict[str, SourceRole]] = {"bf16": "bf16", "nvfp4": "nvfp4"}


@dataclass(frozen=True, slots=True)
class SourceRoleError(RuntimeError):
    source_role: str

    def __str__(self) -> str:
        return f"Unknown source_role: {self.source_role!r}; expected bf16 or nvfp4"


@dataclass(frozen=True, slots=True)
class ProvenanceValueError(RuntimeError):
    field_name: str
    revision: str

    def __str__(self) -> str:
        return f"invalid {self.field_name}: {self.revision!r}"


@dataclass(frozen=True, slots=True)
class GpuGuardError(RuntimeError):
    message: str

    def __str__(self) -> str:
        return self.message


@dataclass(frozen=True, slots=True)
class CalibrationHashError(RuntimeError):
    path: str
    expected_sha256: str
    actual_sha256: str

    def __str__(self) -> str:
        return (
            f"calibration SHA256 mismatch for {self.path}: "
            f"expected {self.expected_sha256}, got {self.actual_sha256}"
        )


@dataclass(frozen=True, slots=True)
class SnapshotRevisionError(RuntimeError):
    path: str
    source_kind: str
    expected_revision: str
    actual_revision: str

    def __str__(self) -> str:
        return (
            f"local snapshot {self.source_kind} revision mismatch for {self.path}: "
            f"expected {self.expected_revision}, got {self.actual_revision}"
        )


@dataclass(frozen=True, slots=True)
class CalibrationProvenance:
    path: str
    expected_sha256: str

    def __post_init__(self) -> None:
        if not self.path:
            raise ProvenanceValueError("calibration_path", self.path)
        if len(self.expected_sha256) != 64:
            raise ProvenanceValueError("calibration_sha256", self.expected_sha256)
        if any(character not in "0123456789abcdefABCDEF" for character in self.expected_sha256):
            raise ProvenanceValueError("calibration_sha256", self.expected_sha256)


@dataclass(frozen=True, slots=True)
class GpuGuardConfig:
    physical_index: int
    expected_uuid: str

    def __post_init__(self) -> None:
        if not self.expected_uuid:
            raise GpuGuardError("expected GPU UUID must be non-empty")


class GpuQuery(Protocol):
    def visible_devices(self) -> str | None: ...

    def logical_cuda_0_uuid(self) -> str: ...


@dataclass(frozen=True, slots=True)
class StaticGpuQuery:
    visible_devices_value: str | None
    logical_cuda_0_uuid_value: str

    def visible_devices(self) -> str | None:
        return self.visible_devices_value

    def logical_cuda_0_uuid(self) -> str:
        return self.logical_cuda_0_uuid_value


@dataclass(frozen=True, slots=True)
class ProvenanceConfig:
    model_revision: str
    tokenizer_revision: str
    source_role: str
    dtype: str
    calibration: CalibrationProvenance
    gpu_guard: GpuGuardConfig
    argv: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        parse_source_role(self.source_role)
        for field_name, revision in (
            ("model_revision", self.model_revision),
            ("tokenizer_revision", self.tokenizer_revision),
        ):
            if not revision or any(character.isspace() for character in revision):
                raise ProvenanceValueError(field_name, revision)

    def parsed_source_role(self) -> SourceRole:
        return parse_source_role(self.source_role)


@dataclass(frozen=True, slots=True)
class ProvenanceBuildInputs:
    model_id: str
    loaded_source_kind: str
    source_metadata: Mapping[str, JsonValue] | None
    tokenizer: TokenizerLike
    quantizer_config: Mapping[str, JsonValue]
    activation_config: Mapping[str, JsonValue]


def parse_source_role(source_role: str) -> SourceRole:
    try:
        return SOURCE_ROLES[source_role]
    except KeyError:
        raise SourceRoleError(source_role) from None


def revision_kwargs(model_id: str, revision: str | None) -> dict[str, str]:
    if Path(model_id).exists() or revision is None:
        return {}
    return {"revision": revision}


def preflight_provenance(
    model_id: str,
    config: ProvenanceConfig,
    gpu_query: GpuQuery | None = None,
) -> None:
    config.parsed_source_role()
    verify_calibration(config.calibration)
    if Path(model_id).exists():
        verify_local_snapshot(
            model_id,
            config.model_revision,
            config.tokenizer_revision,
        )
    verify_gpu_guard(config.gpu_guard, gpu_query or CommandGpuQuery())


def verify_calibration(calibration: CalibrationProvenance) -> str:
    actual = sha256_file(Path(calibration.path))
    if actual != calibration.expected_sha256:
        raise CalibrationHashError(calibration.path, calibration.expected_sha256, actual)
    return actual


def verify_gpu_guard(config: GpuGuardConfig, query: GpuQuery) -> None:
    if config.physical_index != 7:
        raise GpuGuardError(
            f"DeepSeek experiment requires physical GPU index 7; got {config.physical_index}"
        )
    visible = query.visible_devices()
    if visible != "7":
        raise GpuGuardError(
            f"CUDA_VISIBLE_DEVICES must contain exactly physical GPU 7; got {visible!r}"
        )
    actual_uuid = query.logical_cuda_0_uuid()
    if actual_uuid != config.expected_uuid:
        raise GpuGuardError(
            "logical cuda:0 UUID mismatch: "
            f"expected {config.expected_uuid}, got {actual_uuid}"
        )


def verify_local_snapshot(
    model_id: str,
    expected_model_revision: str,
    expected_tokenizer_revision: str,
) -> LocalSnapshotMetadata:
    metadata = local_snapshot_metadata(model_id)
    if metadata.path is None or metadata.originating_revision is None:
        raise SnapshotMetadataError(f"missing local snapshot provenance for {model_id}")
    if metadata.originating_revision != expected_model_revision:
        raise SnapshotRevisionError(
            metadata.path,
            "model",
            expected_model_revision,
            metadata.originating_revision,
        )
    if metadata.tokenizer_revision != expected_tokenizer_revision:
        raise SnapshotRevisionError(
            metadata.path,
            "tokenizer",
            expected_tokenizer_revision,
            str(metadata.tokenizer_revision),
        )
    return metadata


def build_provenance_record(
    config: ProvenanceConfig,
    inputs: ProvenanceBuildInputs,
) -> JsonObject:
    local = local_snapshot_metadata(inputs.model_id)
    calibration_sha = verify_calibration(config.calibration)
    loaded_tokenizer_hashes = tokenizer_hashes(inputs.tokenizer)
    if (
        local.tokenizer_hashes is not None
        and loaded_tokenizer_hashes != local.tokenizer_hashes
    ):
        raise SnapshotMetadataError(
            f"loaded tokenizer hashes do not match local snapshot {inputs.model_id}"
        )
    return {
        "model_revision": config.model_revision,
        "tokenizer_revision": config.tokenizer_revision,
        "local_cache_or_snapshot_path": local.path,
        "originating_repo": local.originating_repo,
        "originating_revision": local.originating_revision,
        "originating_tokenizer_repo": local.tokenizer_repo,
        "originating_tokenizer_revision": local.tokenizer_revision,
        "source_role": config.parsed_source_role(),
        "loaded_source_kind": inputs.loaded_source_kind,
        "physical_gpu_index": config.gpu_guard.physical_index,
        "expected_gpu_uuid": config.gpu_guard.expected_uuid,
        "calibration_path": config.calibration.path,
        "calibration_sha256": calibration_sha,
        "argv": list(config.argv),
        "package_git": package_git_metadata(),
        "tokenizer_hashes": loaded_tokenizer_hashes.as_dict(),
        "dtype": config.dtype,
        "quantizer_config": dict(inputs.quantizer_config),
        "activation_config": dict(inputs.activation_config),
        "source_metadata": (
            dict(inputs.source_metadata) if inputs.source_metadata is not None else None
        ),
    }


def build_manifest_only_record(
    model_id: str,
    config: ProvenanceConfig,
    quantizer_config: Mapping[str, JsonValue] | None = None,
    activation_config: Mapping[str, JsonValue] | None = None,
) -> JsonObject:
    local = local_snapshot_metadata(model_id)
    if local.path is None or local.tokenizer_hashes is None:
        raise SnapshotMetadataError("manifest-only provenance requires a local snapshot")
    calibration_sha = verify_calibration(config.calibration)
    return {
        "model": model_id,
        "model_revision": config.model_revision,
        "tokenizer_revision": config.tokenizer_revision,
        "local_cache_or_snapshot_path": local.path,
        "originating_repo": local.originating_repo,
        "originating_revision": local.originating_revision,
        "originating_tokenizer_repo": local.tokenizer_repo,
        "originating_tokenizer_revision": local.tokenizer_revision,
        "source_role": config.parsed_source_role(),
        "physical_gpu_index": config.gpu_guard.physical_index,
        "expected_gpu_uuid": config.gpu_guard.expected_uuid,
        "calibration_path": config.calibration.path,
        "calibration_sha256": calibration_sha,
        "argv": list(config.argv),
        "package_git": package_git_metadata(),
        "tokenizer_hashes": local.tokenizer_hashes.as_dict(),
        "dtype": config.dtype,
        "quantizer_config": dict(quantizer_config or {}),
        "activation_config": dict(activation_config or {}),
    }
