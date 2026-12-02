#!/bin/bash
# Profiler script for CUDA LU variants on all 5 datasets
# Uses CUDA Events timing (alternative to nvprof on Jetson)
# 
# Datasets: MINI(32), SMALL(128), STANDARD(1024), LARGE(2000), EXTRALARGE(4000)
# Variants: 1d_thread, 1d_block, 1d_fused, 2d
#
# Usage: ./profile_all_datasets.sh [repetitions]
# Default: 5 repetitions

set -e

REPETITIONS=${1:-5}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="$SCRIPT_DIR/timing_results_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULTS_DIR"

echo "======================================================================"
echo "CUDA LU Decomposition - Profiling All Datasets"
echo "======================================================================"
echo "Using:       CUDA Events (alternative to nvprof)"
echo "Datasets:    5 (MINI=32, SMALL=128, STANDARD=1024, LARGE=2000, XLARGE=4000)"
echo "Variants:    4 (1d_thread, 1d_block, 1d_fused, 2d)"
echo "Repetitions: $REPETITIONS"
echo "Results:     $RESULTS_DIR"
echo "======================================================================"
echo ""

# Define datasets
declare -A DATASETS=(
  ["mini"]="MINI_DATASET:32"
  ["small"]="SMALL_DATASET:128"
  ["standard"]="STANDARD_DATASET:1024"
  ["large"]="LARGE_DATASET:2000"
  ["xlarge"]="EXTRALARGE_DATASET:4000"
)

MASTER_CSV="$RESULTS_DIR/all_timing_results.csv"
echo "Dataset,N,Variant,H2D_ms,Kernel_ms,D2H_ms,Total_ms,BW_GBps,MaxAbsErr,MaxRelErr,Status" > "$MASTER_CSV"

cd "$SCRIPT_DIR"

for dataset_name in mini small standard large xlarge; do
  IFS=':' read -r dataset_flag n_value <<< "${DATASETS[$dataset_name]}"
  
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo "Compiling for $dataset_name (N=$n_value, $dataset_flag)"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  
  binary="timing_profiler_${dataset_name}"
  compile_flag="-D$dataset_flag"
  
  if nvcc -O3 $compile_flag -I. -o "$binary" timing_example.cu lu.c -lm 2>&1; then
    echo "✓ Compilation successful: $binary"
    echo ""
    
    echo "Running $REPETITIONS repetitions for $dataset_name (N=$n_value)..."
    output_file="$RESULTS_DIR/timing_${dataset_name}.txt"
    
    if ./"$binary" "$REPETITIONS" 2>&1 | tee "$output_file"; then
      echo "✓ Execution successful, results saved to $output_file"
      echo ""
      
      # Parse output and add to master CSV
      # Extract lines after the header (Variant, H2D, Kernel, D2H, Total, BW, ...)
      grep -E "^(1d_thread|1d_block|1d_fused|2d)" "$output_file" | while read line; do
        variant=$(echo "$line" | awk '{print $1}')
        h2d=$(echo "$line" | awk '{print $2}')
        kernel=$(echo "$line" | awk '{print $3}')
        d2h=$(echo "$line" | awk '{print $4}')
        total=$(echo "$line" | awk '{print $5}')
        bw=$(echo "$line" | awk '{print $6}')
        abs_err=$(echo "$line" | awk '{print $7}')
        rel_err=$(echo "$line" | awk '{print $8}')
        status=$(echo "$line" | awk '{print $9}')
        
        echo "$dataset_name,$n_value,$variant,$h2d,$kernel,$d2h,$total,$bw,$abs_err,$rel_err,$status" >> "$MASTER_CSV"
      done
    else
      echo "✗ Execution failed for $dataset_name"
      exit 1
    fi
  else
    echo "✗ Compilation failed for $dataset_name"
    exit 1
  fi
  
  echo ""
done

echo "======================================================================"
echo "✓ All profiling completed successfully!"
echo "======================================================================"
echo ""
echo "Results summary saved to: $MASTER_CSV"
echo ""
echo "Master CSV preview:"
head -6 "$MASTER_CSV"
echo "..."
echo ""
echo "To view full results:"
echo "  cat $MASTER_CSV"
echo "  column -t -s',' $MASTER_CSV  # Pretty print"
echo ""

# Generate summary statistics
echo "======================================================================"
echo "Summary by Dataset"
echo "======================================================================"
echo ""

for dataset_name in mini small standard large xlarge; do
  IFS=':' read -r dataset_flag n_value <<< "${DATASETS[$dataset_name]}"
  
  echo "Dataset: $dataset_name (N=$n_value)"
  echo "──────────────────────────────────────────────────────────────────"
  
  grep "^$dataset_name," "$MASTER_CSV" | sort -t',' -k3 | \
  awk -F',' '{
    printf "  %-12s: Total=%8.2f ms (H2D=%6.2f + Kernel=%7.2f + D2H=%6.2f) | BW=%7.2f GB/s | %s\n", 
      $3, $7, $4, $5, $6, $8, $11
  }'
  
  echo ""
done

echo "======================================================================"
echo "Speedup Analysis (vs CPU reference)"
echo "======================================================================"
echo ""
echo "Note: To calculate speedup, compare GPU Total_ms with CPU time from"
echo "      compare_lu output or lu.c CPU reference execution."
echo ""
echo "Formula: Speedup = CPU_time_ms / GPU_total_ms"
echo ""
echo "Example for N=1024 (from previous results):"
echo "  CPU:    ~1234 ms"
echo "  GPU 2d:  ~21 ms"
echo "  Speedup: 1234/21 = 58.8x"
echo ""

echo "======================================================================"
echo "Next steps:"
echo "======================================================================"
echo ""
echo "1. Review individual timing files in: $RESULTS_DIR/"
echo "2. Compare with compare_lu.cu wall-clock measurements"
echo "3. Use all_timing_results.csv for plotting (gnuplot, matplotlib, etc)"
echo "4. Add these measurements to RESOCONTO_CUDA.md"
echo ""
