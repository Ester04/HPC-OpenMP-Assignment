#!/usr/bin/env bash
set -euo pipefail

dir=$(cd -- "$(dirname -- "$0")" && pwd)
LU_IMPLEMENTATION=streams exec bash "$dir/run_comparison.sh" "$@"
