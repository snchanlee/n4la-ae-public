#!/usr/bin/env bash
# Run the release image with persistent host-owned outputs and the selected GPUs.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: ./docker-run.sh [--gpus 0[,1]] [run.sh options]
  ./docker-run.sh --review                  Offline CPU figures
  ./docker-run.sh --gpus 0                  GPU menu on one device
  ./docker-run.sh --gpus 0,1                GPU menu on a shared allocation
N4LA_RESULTS and HF_HOME select the host output and Hugging Face cache.
EOF
}
devices=''
exclusive=false
while (($#)); do
    case "$1" in
        --gpus) [[ -n ${2:-} ]] || { usage >&2; exit 2; }
                devices=$2; shift 2 ;;
        --exclusive) exclusive=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) break ;;
    esac
done
image=n4la-ae:hpca2027
if ! docker image inspect "$image" >/dev/null; then
    echo "Load the release archive with zstd -dc ../n4la-ae-hpca2027.tar.zst | docker load, or build the Dockerfile." >&2
    exit 1
fi
results=${N4LA_RESULTS:-$PWD/results}
mkdir -p -- "$results"
opts=(--rm -i --volume "$(realpath "$results"):/artifact/results")
[[ ! -t 0 || ! -t 1 ]] || opts+=(-t)
security=$(docker info --format '{{json .SecurityOptions}}')
if [[ $security != *name=rootless* ]]; then
    opts+=(--user "$(id -u):$(id -g)")
    for group in $(id -G); do opts+=(--group-add "$group"); done
fi
if [[ -n $devices ]]; then
    if [[ ! $devices =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)(,([0-9]+|GPU-[0-9a-fA-F-]+))*$ ]]; then
        echo "Use comma-separated assigned GPU indices or UUIDs." >&2; exit 2
    fi
    IFS=, read -ra requested <<< "$devices"
    uuids=()
    for gpu in "${requested[@]}"; do
        uuid=$(nvidia-smi --id="$gpu" --query-gpu=uuid --format=csv,noheader,nounits)
        [[ $uuid =~ ^GPU-[0-9a-fA-F-]{36}$ ]] || { echo "Cannot resolve GPU $gpu" >&2; exit 2; }
        uuids+=("$uuid")
    done
    selected=$(IFS=,; echo "${uuids[*]}")
    leases=${N4LA_PAPER_LEASE_DIR:-}
    if [[ -z $leases && $exclusive == true ]]; then
        leases="${XDG_STATE_HOME:-$HOME/.local/state}/n4la/gpu-leases"
        mkdir -p -- "$leases"
    fi
    if [[ -n $leases && ( ! -d $leases || ! -w $leases ) ]]; then
        echo "Set N4LA_PAPER_LEASE_DIR to the existing writable host lock directory, or use --exclusive on a dedicated machine." >&2
        exit 2
    fi
    cache=${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}
    mkdir -p -- "$cache"
    opts+=(--gpus "\"device=$selected\"" --shm-size=8g
           --volume "$(realpath "$cache"):/hf" --env "N4LA_PAPER_GPUS=$selected")
    [[ -z $leases ]] || opts+=(--volume "$(realpath "$leases"):/leases" --env N4LA_PAPER_LEASE_DIR=/leases)
    [[ -z ${HF_TOKEN:-} ]] || opts+=(--env HF_TOKEN)
    if [[ -n ${HF_TOKEN_PATH:-} ]]; then
        [[ -f $HF_TOKEN_PATH && -r $HF_TOKEN_PATH ]] || { echo "Cannot read HF_TOKEN_PATH." >&2; exit 2; }
        opts+=(--volume "$(realpath "$HF_TOKEN_PATH"):/run/hf-token:ro" --env HF_TOKEN_PATH=/run/hf-token)
    fi
elif [[ $exclusive == true ]]; then
    echo "--exclusive needs --gpus." >&2; exit 2
else
    opts+=(--network none)
fi
if [[ ${1:-} == -- ]]; then
    shift
    (($#)) || { usage >&2; exit 2; }
    exec docker run "${opts[@]}" "$image" "$@"
fi
exec docker run "${opts[@]}" "$image" ./run.sh "$@"
