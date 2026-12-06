#!/bin/sh
# Reproduce the offline CPU figures and the one-window GPU Quick profile.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
gpu=${N4LA_PAPER_GPUS:-}
lease=${N4LA_PAPER_LEASE_DIR:-${RESEARCH_GPU_LEASE_DIR:-}}
cache=${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}
out=
py=${PYTHON:-python3.11}
exclusive=0
usage() {
    echo "Usage: ./instructions/one-shot.sh --gpu INDEX_OR_UUID [--python PYTHON3.11] [--hf-home DIR] [--output DIR]"
}
while [ "$#" -gt 0 ]; do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --exclusive) exclusive=1; shift ;;
        --gpu|--lease-dir|--python|--hf-home|--output)
            [ "$#" -ge 2 ] || { usage >&2; exit 2; }
            case "$1" in
                --gpu) gpu=$2;; --lease-dir) lease=$2;; --python) py=$2;;
                --hf-home) cache=$2;; --output) out=$2;;
            esac
            shift 2;;
        *) usage >&2; exit 2;;
    esac
done
[ -n "$gpu" ] || { usage >&2; exit 2; }
if [ "$exclusive" -eq 1 ]; then
    [ -z "$lease" ] || { echo 'Choose either --exclusive or a shared lease directory.' >&2; exit 2; }
    lease=${XDG_STATE_HOME:-$HOME/.local/state}/n4la/gpu-leases
    mkdir -p "$lease"
fi
set --
if [ -n "$lease" ]; then set -- --lease-dir "$lease"; fi
case "$gpu" in *,*) echo 'Quick requires one assigned GPU.' >&2; exit 2;; esac
"$py" -c 'import sys,venv,ensurepip,sqlite3; sys.exit(sys.version_info[:2] != (3,11))' || { echo 'Python 3.11 with venv, ensurepip and sqlite3 is required.' >&2; exit 2; }
[ -n "$out" ] || out="$root/results/one-shot-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$(dirname -- "$out")"
mkdir -- "$out" || { echo 'Choose a fresh output directory.' >&2; exit 2; }
out=$(CDPATH= cd -- "$out" && pwd)
cd "$root"
printf '[1/3] Host check\n'
PYTHON="$py" ./run.sh --check >"$out/check.log" 2>&1 || { tail -20 "$out/check.log" >&2; exit 1; }
printf '[2/3] Offline Figures 8 and 10\n'
PYTHON="$py" ./run.sh --review --work-dir "$out/cpu" >"$out/cpu.log" 2>&1 || { tail -30 "$out/cpu.log" >&2; exit 1; }
printf '[3/3] Qwen3-8B NVFP4 Quick GPU PPL (see %s/quick.log)\n' "$out"
"$py" -B quantization/reproduce.py --config "$root/configs/quick.json" --non-interactive --work-dir "$out/quick" --hf-home "$cache" --gpus "$gpu" "$@" >"$out/quick.log" 2>&1 || { tail -30 "$out/quick.log" >&2; exit 1; }
"$py" - "$out" <<'PY'
import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
for number in (8, 10):
    data = json.loads((p / f"cpu/figure{number}/figure{number}_checks.json").read_text())
    matched = data["matched_printed_precision"]
    total = len(data["checks"])
    print(f"Figure {number}: {matched}/{total} checks matched")
    if matched != total:
        sys.exit(1)
quick = json.loads((p / "quick/summary.json").read_text())
rows = quick["results"]
if len(rows) != 1 or rows[0].get("wiki_ppl") is None or rows[0].get("c4_ppl") is None:
    sys.exit("Quick did not produce both perplexity values")
print(f"Quick WikiText-2 PPL: {rows[0]['wiki_ppl']:.4f}")
print(f"Quick C4 PPL:         {rows[0]['c4_ppl']:.4f}")
print(f"Reports: {p}")
PY
