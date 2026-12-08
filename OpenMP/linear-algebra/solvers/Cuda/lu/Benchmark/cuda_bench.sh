#!/usr/bin/env bash
set -euo pipefail

# Run from any directory:
# bash cuda_bench.sh [output_dir] [repetitions]

if (( $# > 2 )); then
  echo "Uso: $0 [output_dir] [repetitions]" >&2
  exit 1
fi

script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
lu_dir=$(cd -- "$script_dir/.." && pwd)
implementation=${LU_IMPLEMENTATION:-original}
case $implementation in
  original) source_file="$lu_dir/lu_variants.cu"; output_prefix=cuda_bench ;;
  streams) source_file="$lu_dir/lu_variants_streams.cu"; output_prefix=cuda_bench_streams ;;
  device_pivot) source_file="$lu_dir/lu_variants_device_pivot.cu"; output_prefix=cuda_bench_device_pivot ;;
  *) echo "LU_IMPLEMENTATION deve valere original, streams oppure device_pivot." >&2; exit 1 ;;
esac
output=${1:-"$script_dir/${output_prefix}_$(date +%Y%m%d_%H%M%S)"}
requested_reps=${2:-}
nvcc=${NVCC:-nvcc}
nvprof=${NVPROF:-nvprof}
cc=${CC:-cc}
use_sudo=${USE_SUDO:-1}
telemetry=${TELEMETRY:-1}
tegrastats=${TEGRASTATS:-tegrastats}
telemetry_interval=${TELEMETRY_INTERVAL_MS:-100}

if [[ $telemetry != 0 && $telemetry != 1 ]]; then
  echo "TELEMETRY deve valere 0 oppure 1." >&2
  exit 1
fi
if [[ ! $telemetry_interval =~ ^[1-9][0-9]*$ ]] ||
   (( ${#telemetry_interval} > 6 )); then
  echo "TELEMETRY_INTERVAL_MS deve essere un intero positivo (massimo 6 cifre)." >&2
  exit 1
fi
if [[ $telemetry == 1 ]] && ! command -v "$tegrastats" >/dev/null 2>&1; then
  echo "tegrastats non disponibile. Per eseguire senza telemetria, impostare TELEMETRY=0." >&2
  exit 1
fi

if [[ -n $requested_reps ]] &&
   { [[ ! $requested_reps =~ ^[1-9][0-9]*$ ]] ||
     (( ${#requested_reps} > 6 )) ||
     (( 10#$requested_reps > 100000 )); }; then
  echo "Le ripetizioni devono essere un intero positivo (massimo 100000)." >&2
  exit 1
fi

for tool in "$nvcc" "$nvprof" "$cc" python3 awk; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "Strumento non disponibile: $tool" >&2
    exit 1
  fi
done
nvprof=$(command -v "$nvprof")

if [[ -e $output ]]; then
  echo "La directory di output esiste gia': $output" >&2
  exit 1
fi
mkdir -p "$output"
output=$(cd -- "$output" && pwd)

case $use_sudo in
  1)
    if ! command -v sudo >/dev/null 2>&1; then
      echo "USE_SUDO=1 ma sudo non e' disponibile (impostare USE_SUDO=0 per disattivarlo)." >&2
      exit 1
    fi
    sudo -v
    profiler=(sudo "$nvprof")
    ;;
  0)
    profiler=("$nvprof")
    ;;
  *)
    echo "USE_SUDO deve valere 0 oppure 1." >&2
    exit 1
    ;;
esac

{
  date
  uname -a
  "$nvcc" --version
  "$nvprof" --version
  printf 'Implementazione: %s (%s)\n' "$implementation" "$source_file"
  printf 'CUDA_ARCH: %s\n' "${CUDA_ARCH:-default nvcc}"
  printf 'nvprof via sudo: %s\n' "$use_sudo"
  printf 'Ripetizioni: %s\n' "${requested_reps:-5 (3 per N >= 2000)}"
  printf 'Blocchi 1D: 128, 256, 512, 1024\n'
  printf 'Blocchi 2D: 16x16, 32x8, 32x16, 32x32, 64x16\n'
  printf 'Sweep 2D: abilitata\n'
  printf 'Telemetria: %s; intervallo: %s ms\n' "$telemetry" "$telemetry_interval"
} > "$output/environment.txt" 2>&1

build_command=("$nvcc" -O3 -std=c++11)
if [[ -n ${CUDA_ARCH:-} ]]; then
  build_command+=("-arch=$CUDA_ARCH")
fi

binary="$output/${source_file##*/}"
binary=${binary%.cu}
if ! "${build_command[@]}" \
  "$source_file" -o "$binary" >"$output/build.log" 2>&1; then
  cat "$output/build.log" >&2
  echo "Compilazione di $source_file fallita." >&2
  exit 1
fi

csv="$output/results.csv"
printf 'dataset,n,variant,block_x,block_y,repetition,kernel,calls,total_ms,avg_ms,min_ms,max_ms,exit_status,report,app_log\n' > "$csv"

monitor_pid=
stop_monitor() {
  if [[ -n $monitor_pid ]]; then
    if kill -0 "$monitor_pid" 2>/dev/null; then
      if ! kill "$monitor_pid" 2>/dev/null; then
        echo "Impossibile arrestare tegrastats (PID $monitor_pid)." >&2
      fi
      local monitor_status=0
      wait "$monitor_pid" 2>/dev/null || monitor_status=$?
      if (( monitor_status != 0 && monitor_status != 143 )); then
        echo "tegrastats e' terminato con stato $monitor_status." >&2
      fi
    else
      if wait "$monitor_pid"; then
        echo "tegrastats e' terminato prima della fine della misura." >&2
      else
        echo "tegrastats e' terminato con errore prima della fine della misura." >&2
      fi
    fi
    monitor_pid=
  fi
}
trap stop_monitor EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

reps_for() {
  if (( $1 >= 2000 )); then
    echo 3
  else
    echo 5
  fi
}

append_report_rows() {
  python3 - "$@" <<'PY'
import csv
import re
import sys

report, output, dataset, n, variant, block_x, block_y, repetition, rc, app_log = sys.argv[1:]
activities = []

def milliseconds(value):
    match = re.fullmatch(
        r"\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*(ns|us|ms|s)?\s*",
        value,
    )
    if not match:
        return value
    amount = float(match.group(1))
    unit = match.group(2) or "ms"
    scale = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}[unit]
    return amount * scale

try:
    with open(report, newline="") as source:
        for row in csv.reader(source):
            if len(row) >= 8 and row[0].strip() == "GPU activities":
                activities.append(row)
except FileNotFoundError:
    pass

with open(output, "a", newline="") as destination:
    writer = csv.writer(destination)
    if not activities:
        writer.writerow([
            dataset, n, variant, block_x, block_y, repetition, "", "", "", "",
            "", "", rc if rc != "0" else "NO_GPU_ACTIVITIES", report, app_log,
        ])
    else:
        for row in activities:
            writer.writerow([
                dataset, n, variant, block_x, block_y, repetition,
                row[7].split("(")[0].strip(), row[3],
                milliseconds(row[2]), milliseconds(row[4]),
                milliseconds(row[5]), milliseconds(row[6]),
                rc, report, app_log,
            ])

if not activities or rc != "0":
    sys.exit(1)
PY
}

run_profile() {
  local dataset=$1 n=$2 variant=$3 block_x=$4 block_y=$5 repetition=$6
  local tag="${dataset}_${n}_${variant}_${block_x}x${block_y}_r${repetition}"
  local report="$output/${tag}.nvprof.csv"
  local app_log="$output/${tag}.log"
  local rc
  local -a args=("$n" "$variant")

  if [[ $variant == 2d ]]; then
    args+=("$block_x" "$block_y")
  else
    args+=("$block_x")
  fi

  local timing_log="$output/${tag}.timing.log"
  local telemetry_log="$output/${tag}.tegrastats.log"
  echo "[timing] $dataset N=$n $variant block=${block_x}x${block_y} rep=$repetition" >&2
  if [[ $telemetry == 1 ]]; then
    "$tegrastats" --interval "$telemetry_interval" >"$telemetry_log" 2>&1 &
    monitor_pid=$!
  fi
  if ! "$binary" "${args[@]}" >"$timing_log" 2>&1; then
    stop_monitor
    echo "Misura non profilata fallita: $tag (vedere $timing_log)." >&2
    return 1
  fi
  stop_monitor
  if ! python3 "$script_dir/cuda_bench_stats.py" record "$output" "$dataset" \
    "$n" "$variant" "$block_x" "$block_y" "$repetition" "$timing_log" \
    "$telemetry_log" "$telemetry"; then
    echo "Impossibile registrare la misura: $tag." >&2
    return 1
  fi

  echo "[nvprof] $dataset N=$n $variant block=${block_x}x${block_y} rep=$repetition" >&2
  if "${profiler[@]}" --csv --normalized-time-unit ms --log-file "$report" \
    "$binary" "${args[@]}" >"$app_log" 2>&1; then
    rc=0
  else
    rc=$?
    status=1
    echo "Profilazione fallita: $tag (vedere $app_log)." >&2
  fi

  if grep -q 'ERR_NVGPUCTRPERM' "$report" "$app_log" 2>/dev/null; then
    if [[ $use_sudo == 1 ]]; then
      echo "ERR_NVGPUCTRPERM anche con sudo: abilita l'accesso ai contatori GPU sul Jetson." >&2
    else
      echo "ERR_NVGPUCTRPERM: riprovare con USE_SUDO=1." >&2
    fi
    echo "Profilazione interrotta; nessuna attivita' GPU puo' essere riportata." >&2
    return 1
  fi

  if ! append_report_rows "$report" "$csv" "$dataset" "$n" "$variant" \
    "$block_x" "$block_y" "$repetition" "$rc" "$app_log"; then
    status=1
    if grep -Eq 'No kernels were profiled|No API activities were profiled' \
      "$report" 2>/dev/null; then
      echo "nvprof non ha raccolto attivita' per questa esecuzione." >&2
    else
      echo "Nessuna attivita' GPU valida nel report: $report" >&2
    fi
    echo "Profilazione interrotta. Report: $report; log applicazione: $app_log" >&2
    return 1
  fi
}

datasets=(MINI SMALL STANDARD LARGE EXTRALARGE)
one_d_variants=(1d_thread 1d_block 1d_fused)
one_d_threads=(32 64 128 256 512 1024)
block_xs=(16 32 32 32 64)
block_ys=(16 8 16 32 16)
status=0

for dataset in "${datasets[@]}"; do
  dataset_flags=("-D${dataset}_DATASET")
  n=$("$cc" -E -dM -x c "${dataset_flags[@]}" -include "$lu_dir/lu.h" \
    - </dev/null |
    awk '$2 == "N" { print $3 }')
  if [[ ! $n =~ ^[0-9]+$ ]] || (( n < 2 )); then
    echo "Impossibile leggere N da lu.h per $dataset: '$n'" >&2
    exit 1
  fi

  reps=${requested_reps:-$(reps_for "$n")}

  for variant in "${one_d_variants[@]}"; do
    for threads in "${one_d_threads[@]}"; do
      for ((repetition = 1; repetition <= reps; repetition++)); do
        run_profile "$dataset" "$n" "$variant" "$threads" NA "$repetition"
      done
    done
  done

#for index in "${!block_xs[@]}"; do
#  block_x=${block_xs[$index]}
#  block_y=${block_ys[$index]}
#  for ((repetition = 1; repetition <= reps; repetition++)); do
#    run_profile "$dataset" "$n" 2d "$block_x" "$block_y" "$repetition"
#  done
#done
done

python3 "$script_dir/cuda_bench_stats.py" summarize "$output"
echo "Risultati: $csv"
echo "Tempi e telemetria: $output/timings.csv; statistiche: $output/summary.csv"
exit "$status"
