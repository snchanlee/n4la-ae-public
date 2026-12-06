#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

supports_runner() {
    "$1" -c 'import sys; raise SystemExit(int(sys.version_info < (3, 10)))' >/dev/null 2>&1
}

for candidate in "${PYTHON:-}" python3.11 python3 python3.12 python3.10; do
    if [ -n "$candidate" ] && supports_runner "$candidate"; then
        exec "$candidate" -B "$root/tools/run_artifact.py" "$@"
    fi
done

printf '%s\n' 'N4LA requires Python 3.10+ for CPU workflows and Python 3.11 for GPU workflows.' >&2
if [ ! -t 0 ]; then
    exit 1
fi
while :; do
    printf '%s' 'Path to an installed Python executable [q to quit]: ' >&2
    IFS= read -r candidate || exit 1
    [ "$candidate" != q ] || exit 130
    if [ -n "$candidate" ] && supports_runner "$candidate"; then
        exec "$candidate" -B "$root/tools/run_artifact.py" "$@"
    fi
    printf '%s\n' 'That interpreter could not run Python 3.10 or newer.' >&2
done
