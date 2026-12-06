from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import shlex
import sys

from .io import write_json
from .provenance import (
    CalibrationProvenance,
    CommandGpuQuery,
    GpuGuardConfig,
    ProvenanceConfig,
    build_manifest_only_record,
    preflight_provenance,
)
from .provenance_runtime import JsonObject


@dataclass(frozen=True, slots=True)
class CliJsonError(RuntimeError):
    field: str
    value: str

    def __str__(self) -> str:
        return f"{self.field} must be a JSON object: {self.value!r}"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and write DeepSeek experiment source provenance."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--tokenizer-revision", required=True)
    parser.add_argument("--source-role", choices=("bf16", "nvfp4"), required=True)
    parser.add_argument("--dtype", required=True)
    parser.add_argument("--physical-gpu-index", type=int, required=True)
    parser.add_argument("--expected-gpu-uuid", required=True)
    parser.add_argument("--calibration-path", required=True)
    parser.add_argument("--calibration-sha256", required=True)
    parser.add_argument("--quantizer-config-json", required=True)
    parser.add_argument("--activation-config-json", required=True)
    parser.add_argument("--gpu-visible-devices-command")
    parser.add_argument("--gpu-uuid-command")
    return parser


def _json_object(raw: str, field: str) -> JsonObject:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise CliJsonError(field, raw) from error
    if not isinstance(parsed, dict):
        raise CliJsonError(field, raw)
    return parsed


def _command(raw: str | None) -> tuple[str, ...] | None:
    if raw is None:
        return None
    command = tuple(shlex.split(raw))
    if not command:
        raise CliJsonError("GPU query command", raw)
    return command


def run(argv: Sequence[str] | None = None) -> Path:
    cli_argv = tuple(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(cli_argv)
    config = ProvenanceConfig(
        model_revision=args.model_revision,
        tokenizer_revision=args.tokenizer_revision,
        source_role=args.source_role,
        dtype=args.dtype,
        calibration=CalibrationProvenance(
            path=args.calibration_path,
            expected_sha256=args.calibration_sha256,
        ),
        gpu_guard=GpuGuardConfig(
            physical_index=args.physical_gpu_index,
            expected_uuid=args.expected_gpu_uuid,
        ),
        argv=cli_argv,
    )
    query = CommandGpuQuery(
        visible_devices_command=_command(args.gpu_visible_devices_command),
        logical_uuid_command=_command(args.gpu_uuid_command),
    )
    preflight_provenance(args.model, config, query)
    manifest = build_manifest_only_record(
        args.model,
        config,
        quantizer_config=_json_object(
            args.quantizer_config_json,
            "--quantizer-config-json",
        ),
        activation_config=_json_object(
            args.activation_config_json,
            "--activation-config-json",
        ),
    )
    output = Path(args.output_dir) / "provenance_manifest.json"
    write_json(output, manifest)
    return output


def main() -> None:
    run()


if __name__ == "__main__":
    main()
