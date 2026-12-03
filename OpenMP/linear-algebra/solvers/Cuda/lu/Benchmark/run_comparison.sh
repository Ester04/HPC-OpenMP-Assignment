#!/usr/bin/env bash
# Run from any directory:
# bash run_comparison.sh [output_dir] [repetitions] [large_block_x large_block_y]
set -euo pipefail

if (( $# > 4 || $# == 3 )); then
  echo "Uso: $0 [output_dir] [repetitions] [large_block_x large_block_y]" >&2
  exit 1
fi

dir=$(cd -- "$(dirname -- "$0")" && pwd)
output=${1:-"$dir/comparison_$(date +%Y%m%d_%H%M%S)"}
reps=${2:-3}
large_block_x=${3:-}
large_block_y=${4:-}
nvcc=${NVCC:-nvcc}
cc=${CC:-cc}

if [[ -n $large_block_x && -z $large_block_y ]] ||
   [[ -z $large_block_x && -n $large_block_y ]]; then
  echo "Specificare entrambe le dimensioni del blocco LARGE." >&2
  exit 1
fi
if [[ ! $reps =~ ^[1-9][0-9]*$ ]] || (( ${#reps} > 9 )); then
  echo "Le ripetizioni devono essere un intero positivo (massimo 9 cifre)." >&2
  exit 1
fi
if [[ -n $large_block_x ]]; then
  for dimension in "$large_block_x" "$large_block_y"; do
    if [[ ! $dimension =~ ^[1-9][0-9]*$ ]] ||
       (( ${#dimension} > 10 )) ||
       (( 10#$dimension > 2147483647 )); then
      echo "Le dimensioni del blocco LARGE devono essere interi positivi." >&2
      exit 1
    fi
  done
fi
for tool in "$nvcc" "$cc" python3; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "Strumento non disponibile: $tool" >&2
    exit 1
  fi
done
if [[ -e "$output" ]]; then
  echo "La directory di output esiste gia': $output" >&2
  exit 1
fi
mkdir -p "$output"
output=$(cd -- "$output" && pwd)

{
  date
  uname -a
  "$nvcc" --version
  "$cc" --version
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
  else
    echo "nvidia-smi non disponibile; descrivere manualmente la GPU."
  fi
  printf 'Ripetizioni: %s\nCUDA_ARCH: %s\n' "$reps" "${CUDA_ARCH:-default nvcc}"
  printf 'Blocco 2D LARGE: %s\n' \
    "${large_block_x:-default (64x16)}${large_block_x:+x${large_block_y}}"
} > "$output/environment.txt"

arch_flags=()
if [[ -n ${CUDA_ARCH:-} ]]; then
  arch_flags+=("-arch=$CUDA_ARCH")
fi
"$cc" -O3 -c "$dir/../utilities/polybench.c" -o "$output/polybench.o"
printf 'N,variant,repetition,kernel_ms,total_ms,max_abs,max_rel,status\n' > "$output/raw.csv"
status=0
for dataset in MINI SMALL STANDARD LARGE EXTRALARGE; do
  echo "Compilazione ed esecuzione: $dataset" >&2
  "$nvcc" -O3 -std=c++11 "${arch_flags[@]}" -I"$dir/../utilities" \
    "-D${dataset}_DATASET" "$dir/compare_lu.cu" "$output/polybench.o" \
    -o "$output/compare_$dataset"
  run_args=("$reps")
  if [[ $dataset == LARGE && -n $large_block_x ]]; then
    run_args+=("$large_block_x" "$large_block_y")
  fi
  if ! "$output/compare_$dataset" "${run_args[@]}" >> "$output/raw.csv"; then
    echo "Esecuzione o verifica fallita per $dataset; vedere raw.csv." >&2
    status=1
  fi
done

python3 - "$output/raw.csv" "$output/summary.csv" <<'PY'
import csv
import statistics
import sys

with open(sys.argv[1], newline="") as source:
    rows = list(csv.DictReader(source))
groups = {}
for row in rows:
    groups.setdefault((row["N"], row["variant"]), []).append(row)

with open(sys.argv[2], "w", newline="") as dest:
    fields = ["N", "variant", "samples", "kernel_median_ms",
              "total_median_ms", "kernel_speedup_vs_cpu",
              "total_speedup_vs_cpu", "max_abs", "max_rel", "status"]
    writer = csv.DictWriter(dest, fieldnames=fields)
    writer.writeheader()
    for (n, variant), samples in groups.items():
        base = groups.get((n, "cpu_base"), [])
        if not base:
            raise SystemExit(f"Riferimento CPU mancante per N={n}")
        cpu = statistics.median(float(row["kernel_ms"]) for row in base)
        kernel = statistics.median(float(row["kernel_ms"]) for row in samples)
        totals = [float(row["total_ms"]) for row in samples if row["total_ms"]]
        total = statistics.median(totals) if totals else None
        states = {row["status"] for row in samples}
        status = "FAIL" if "FAIL" in states else (
            "REFERENCE" if variant == "cpu_base" else "PASS")
        writer.writerow({
            "N": n, "variant": variant, "samples": len(samples),
            "kernel_median_ms": kernel, "total_median_ms": total,
            "kernel_speedup_vs_cpu": cpu / kernel if kernel > 0 else "",
            "total_speedup_vs_cpu": cpu / total if total and total > 0 else "",
            "max_abs": max(float(row["max_abs"]) for row in samples),
            "max_rel": max(float(row["max_rel"]) for row in samples),
            "status": status,
        })
PY

echo "Risultati: $output"
exit "$status"
