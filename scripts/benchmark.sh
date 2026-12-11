#!/usr/bin/env bash
# Runs BinaryMatcherCUDA for several N and prints a Markdown table.
# Usage: scripts/benchmark.sh [--seed S] <path-to-BinaryMatcherCUDA> [N ...]
#   --seed S: use seed S for every run, so the sweep can be repeated with the same descriptors.
#             Without it, every run picks its own random seed (printed to stderr).
set -euo pipefail

usage() {
    echo "Usage: $0 [--seed S] <path-to-BinaryMatcherCUDA> [N ...]" >&2
    exit 1
}

seed_args=()
if [[ $# -ge 1 && "$1" == "--seed" ]]; then
    [[ $# -ge 2 ]] || usage
    seed_args=(--seed "$2")
    shift 2
fi

[[ $# -ge 1 ]] || usage

binary="$1"
shift

if [[ $# -eq 0 ]]; then
    set -- 32000 64000 96000 128000 160000
fi

"$binary" --header
for n in "$@"; do
    "$binary" "${seed_args[@]}" "$n"
done
