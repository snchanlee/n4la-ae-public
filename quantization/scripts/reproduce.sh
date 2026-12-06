#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
case "${1:-}" in
    quick|full)
        profile=$1; shift
        set -- --profile "$profile" "$@"
        ;;
    check|plan|prepare|env)
        action=$1; shift
        case "$action" in
            prepare) action=prepare-only ;;
            env) action=prepare-env ;;
        esac
        set -- "--$action" "$@"
        ;;
esac
exec "${PYTHON:-python3}" "$ROOT/reproduce.py" "$@"
