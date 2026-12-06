from __future__ import annotations

from pathlib import Path


FRAMEWORK_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = FRAMEWORK_ROOT.parents[1]
EXTERNAL_ROOT = REPO_ROOT / "external"
M2XFP_ROOT = EXTERNAL_ROOT / "M2XFP_ASPLOS26"
MICROSCOPIQ_ROOT = EXTERNAL_ROOT / "MicroScopiQ-LLM-Quantization"


def require_external_source(path: Path, name: str) -> Path:
    """Return a submodule path or raise an actionable setup error."""
    if path.exists() and any(path.iterdir()):
        return path
    raise RuntimeError(
        f"Missing external baseline source for {name}: {path}. "
        "Run `git submodule update --init --recursive` from the repository root."
    )
