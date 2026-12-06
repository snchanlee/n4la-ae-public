#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
for arg do
    case "$arg" in
        --check) exec "$root/run.sh" "$@" ;;
    esac
done
exec "$root/run.sh" --setup "$@"
