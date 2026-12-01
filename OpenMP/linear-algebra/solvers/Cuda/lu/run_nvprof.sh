#!/usr/bin/env bash
# Uso: bash run_nvprof.sh [directory_risultati]
set -euo pipefail

dir=$(cd -- "$(dirname -- "$0")" && pwd)
output=${1:-"$dir/nvprof_$(date +%Y%m%d_%H%M%S)"}
nvcc=${NVCC:-nvcc}
nvprof=${NVPROF:-nvprof}
cc=${CC:-cc}

for tool in "$nvcc" "$nvprof" "$cc"; do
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
  "$nvprof" --version
  "$cc" --version
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
  else
    echo "nvidia-smi non disponibile; descrivere manualmente la GPU."
  fi
  printf 'CUDA_ARCH: %s\n' "${CUDA_ARCH:-default nvcc}"
} > "$output/environment.txt"

arch_flags=()
if [[ -n ${CUDA_ARCH:-} ]]; then
  arch_flags+=("-arch=$CUDA_ARCH")
fi
"$nvcc" -O3 "${arch_flags[@]}" "$dir/lu_variants.cu" -o "$output/lu_variants"

status=0
for dataset in MINI SMALL STANDARD LARGE EXTRALARGE; do
  # Il preprocessore legge N da lu.h invece di duplicare le dimensioni.
  n=$("$cc" -E -dM -x c "-D${dataset}_DATASET" -include "$dir/lu.h" - </dev/null |
      awk '$2 == "N" { print $3 }')
  if [[ ! $n =~ ^[0-9]+$ ]] || (( n < 2 )); then
    echo "Impossibile leggere N da lu.h per $dataset: '$n'" >&2
    exit 1
  fi
  for variant in 1d_thread 1d_block 1d_fused 2d; do
    name="${dataset}_${n}_${variant}"
    report="$output/${name}.csv"
    echo "Profilazione: $dataset N=$n $variant" >&2
    # nvprof produce un riepilogo delle attivita' GPU, kernel e copie inclusi.
    if ! "$nvprof" --csv --log-file "$report" \
        "$output/lu_variants" "$n" "$variant" >"$output/${name}.log" 2>&1; then
      echo "Profilazione fallita: $name; consultare .log e .csv." >&2
      status=1
    elif [[ ! -f $report ]] || ! grep -Eq 'update_(one_thread_per_row|one_block_per_row|and_normalize|two_dimensional)' "$report"; then
      echo "Nessun kernel di aggiornamento nel report $name; verificare la compatibilita' di nvprof." >&2
      status=1
    fi
  done
done

echo "Report nvprof: $output"
exit "$status"
