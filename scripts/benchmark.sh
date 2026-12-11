#!/usr/bin/env bash
# Runs BinaryMatcherCUDA for several N and prints a Markdown table.
# Usage: scripts/benchmark.sh <path-to-BinaryMatcherCUDA> [N ...]
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <path-to-BinaryMatcherCUDA> [N ...]" >&2
    exit 1
fi

binary="$1"
shift

if [[ $# -eq 0 ]]; then
    set -- 32000 64000 96000 128000 160000
fi

"$binary" --header
for n in "$@"; do
    "$binary" "$n"
done
