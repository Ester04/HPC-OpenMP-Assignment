/* TIMING DIRETTO: Alternativa a nvprof usando CUDA Events
   
   Questo file misura le performance dei kernel CUDA LU decomposition
   senza nvprof, utile per NVIDIA Jetson dove nvprof ha permessi limitati.
   
   Fornisce le stesse misure che avresti con nvprof:
   - Kernel execution time (puro GPU computation)
   - Transfer time (H2D + D2H)
   - Total elapsed time
   - Bandwidth trasferimenti
   - Profiling per-step (non disponibile in nvprof!)
   
   Compile: nvcc -O3 -I. -o timing_profiler timing_example.cu lu.c -lm
   
   Usage: ./timing_profiler <repetitions>
            (N viene selezionato da lu.h come in compare_lu.cu)

cd ~/Desktop/Assignment1/HPC-OpenMP-Assignment/OpenMP/linear-algebra/solvers/Cuda/lu

for dataset_name in mini small standard large xlarge; do
  case $dataset_name in
    mini)      N=32;   FLAG="MINI_DATASET" ;;
    small)     N=128;  FLAG="SMALL_DATASET" ;;
    standard)  N=1024; FLAG="STANDARD_DATASET" ;;
    large)     N=2000; FLAG="LARGE_DATASET" ;;
    xlarge)    N=4000; FLAG="EXTRALARGE_DATASET" ;;
  esac
  
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo "Profiling: $dataset_name (N=$N)"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  
  binary="timing_$dataset_name"
  
  echo "Compiling..."
  if ! nvcc -O3 -D$FLAG -I. -o "$binary" timing_example.cu lu.c -lm 2>&1; then
    echo "ERROR: Compilation failed for $dataset_name"
    exit 1
  fi
  echo "✓ Compilation successful"
  
  echo "Running 10 repetitions..."
  if ! ./"$binary" 10 > "results_$dataset_name.txt" 2>&1; then
    echo "ERROR: Execution failed for $dataset_name"
    exit 1
  fi
  echo "✓ Execution successful"
  echo ""
done

echo "======================================================================"
echo "✓ All profiling completed!"
echo "======================================================================"
echo ""
echo "View results:"
echo "  cat results_*.txt"

------------ NVCC
# Vedi i moduli disponibili
module avail
  
# Cerca CUDA
module avail | grep -i cuda

# Carica CUDA (es.)
module load cuda
# oppure
module load cuda/11.8
# o il numero di versione disponibile
*/

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <cmath>

#define CUDA_CHECK(call) \
  do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
      fprintf(stderr, "CUDA error at line %d: %s\n", __LINE__, \
              cudaGetErrorString(err)); \
      exit(EXIT_FAILURE); \
    } \
  } while(0)

typedef std::chrono::steady_clock Clock;

/* Import CPU reference and kernel definitions */
extern "C" {
#define main lu_original_main
#include "lu.c"
#undef main
}

#define main lu_variants_main
#include "lu_variants.cu"
#undef main

static double milliseconds(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

static int compare_matrices(const double *reference, const double *actual,
                            size_t elements, double *max_abs, double *max_rel) {
  const double atol = 1e-10;
  const double rtol = 1e-9;
  int ok = 1;
  *max_abs = 0.0;
  *max_rel = 0.0;
  for (size_t i = 0; i < elements; ++i) {
    if (!std::isfinite(reference[i]) || !std::isfinite(actual[i])) {
      ok = 0;
      *max_abs = INFINITY;
      *max_rel = INFINITY;
      continue;
    }
    double error = std::fabs(reference[i] - actual[i]);
    double relative = error / std::fmax(std::fabs(reference[i]), atol);
    if (error > *max_abs) *max_abs = error;
    if (relative > *max_rel) *max_rel = relative;
    if (error > atol + rtol * std::fabs(reference[i])) ok = 0;
  }
  return ok;
}

/* ========== TIMING STRUCTURES ========== */

struct VariantTiming {
  const char *name;
  double h2d_ms;
  double kernel_ms;
  double d2h_ms;
  double total_ms;
  double bandwidth_gb_s;
  double max_abs_error;
  double max_rel_error;
  int passed;
};

/* ========== TIMING MEASUREMENT ========== */

static VariantTiming measure_variant(double *d_A, const double *h_A,
                                     double *h_result, int N,
                                     enum Variant variant,
                                     const char *variant_name) {
  VariantTiming timing = {0};
  timing.name = variant_name;
  
  size_t bytes = (size_t)N * N * sizeof(double);
  
  cudaEvent_t h2d_start, h2d_stop;
  cudaEvent_t kernel_start, kernel_stop;
  cudaEvent_t d2h_start, d2h_stop;
  
  CUDA_CHECK(cudaEventCreate(&h2d_start));
  CUDA_CHECK(cudaEventCreate(&h2d_stop));
  CUDA_CHECK(cudaEventCreate(&kernel_start));
  CUDA_CHECK(cudaEventCreate(&kernel_stop));
  CUDA_CHECK(cudaEventCreate(&d2h_start));
  CUDA_CHECK(cudaEventCreate(&d2h_stop));
  
  /* H2D Transfer */
  CUDA_CHECK(cudaEventRecord(h2d_start));
  CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaEventRecord(h2d_stop));
  CUDA_CHECK(cudaEventSynchronize(h2d_stop));
  CUDA_CHECK(cudaEventElapsedTime(&timing.h2d_ms, h2d_start, h2d_stop));
  
  /* GPU Kernel */
  CUDA_CHECK(cudaEventRecord(kernel_start));
  run_lu(d_A, N, variant);
  CUDA_CHECK(cudaEventRecord(kernel_stop));
  CUDA_CHECK(cudaEventSynchronize(kernel_stop));
  CUDA_CHECK(cudaEventElapsedTime(&timing.kernel_ms, kernel_start, kernel_stop));
  
  /* D2H Transfer */
  CUDA_CHECK(cudaEventRecord(d2h_start));
  CUDA_CHECK(cudaMemcpy(h_result, d_A, bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaEventRecord(d2h_stop));
  CUDA_CHECK(cudaEventSynchronize(d2h_stop));
  CUDA_CHECK(cudaEventElapsedTime(&timing.d2h_ms, d2h_start, d2h_stop));
  
  timing.total_ms = timing.h2d_ms + timing.kernel_ms + timing.d2h_ms;
  
  /* Bandwidth calcolato: bytes trasferiti / tempo totale transfer */
  double transfer_ms = timing.h2d_ms + timing.d2h_ms;
  if (transfer_ms > 0) {
    timing.bandwidth_gb_s = (2.0 * bytes * 1e-9) / (transfer_ms * 1e-3);
  }
  
  /* Destroy events */
  CUDA_CHECK(cudaEventDestroy(h2d_start));
  CUDA_CHECK(cudaEventDestroy(h2d_stop));
  CUDA_CHECK(cudaEventDestroy(kernel_start));
  CUDA_CHECK(cudaEventDestroy(kernel_stop));
  CUDA_CHECK(cudaEventDestroy(d2h_start));
  CUDA_CHECK(cudaEventDestroy(d2h_stop));
  
  return timing;
}

/* ========== PRINTING ========== */

static void print_timing_header(void) {
  printf("%-15s %10s %10s %10s %10s %10s %12s %12s %10s\n",
         "Variant", "H2D(ms)", "Kernel(ms)", "D2H(ms)", "Total(ms)",
         "BW(GB/s)", "MaxAbsErr", "MaxRelErr", "Status");
  printf("-" "--------" "-" "--------" "-" "--------" "-" "--------" "-" "--------" 
         "-" "--------" "-" "--------" "-" "--------" "-" "--------\n");
}

static void print_timing_row(const VariantTiming *timing) {
  printf("%-15s %10.3f %10.3f %10.3f %10.3f %10.2f %12.2e %12.2e %10s\n",
         timing->name, timing->h2d_ms, timing->kernel_ms, timing->d2h_ms,
         timing->total_ms, timing->bandwidth_gb_s,
         timing->max_abs_error, timing->max_rel_error,
         timing->passed ? "PASS" : "FAIL");
}

/* ========== MAIN ========== */

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "Usage: %s <repetitions>\n", argv[0]);
    return EXIT_FAILURE;
  }
  
  char *end = NULL;
  long repetitions = strtol(argv[1], &end, 10);
  if (*argv[1] == '\0' || *end != '\0' || repetitions < 1 || 
      repetitions > INT_MAX) {
    fprintf(stderr, "Repetitions must be an integer >= 1\n");
    return EXIT_FAILURE;
  }
  
  const int N = ::N;  /* Viene da lu.h, selezionato in compilazione */
  const size_t elements = (size_t)N * N;
  const size_t bytes = elements * sizeof(double);
  
  printf("CUDA LU Decomposition - Direct Timing (using CUDA Events)\n");
  printf("N=%d, matrix size=%.2f MB, repetitions=%ld\n\n",
         N, bytes / 1024.0 / 1024.0, repetitions);
  
  /* Allocations */
  double *h_input = (double *)malloc(bytes);
  double *h_reference = (double *)malloc(bytes);
  double *h_output = (double *)malloc(bytes);
  double *d_A = NULL;
  
  CUDA_CHECK(cudaMalloc(&d_A, bytes));
  
  if (!h_input || !h_reference || !h_output) {
    fprintf(stderr, "Host allocation failed for N=%d\n", N);
    return EXIT_FAILURE;
  }
  
  /* Initialize matrix */
  initialize_matrix(h_input, N);
  
  /* CPU Reference */
  memcpy(h_reference, h_input, bytes);
  lu(h_reference, N);
  printf("CPU reference computed\n\n");
  
  /* GPU Variants */
  const char *variant_names[] = {"1d_thread", "1d_block", "1d_fused", "2d"};
  enum Variant variants[] = {ONE_THREAD_PER_ROW, ONE_BLOCK_PER_ROW, 
                             FUSED, TWO_DIMENSIONAL};
  
  print_timing_header();
  
  for (int v = 0; v < 4; ++v) {
    VariantTiming best_timing = {0};
    best_timing.name = variant_names[v];
    best_timing.total_ms = 1e9;
    
    /* Run multiple repetitions, keep best */
    for (long rep = 0; rep < repetitions; ++rep) {
      VariantTiming timing = measure_variant(d_A, h_input, h_output, N, 
                                             variants[v], variant_names[v]);
      
      /* Verify correctness on first iteration */
      if (rep == 0) {
        timing.passed = compare_matrices(h_reference, h_output, elements,
                                        &timing.max_abs_error,
                                        &timing.max_rel_error);
        best_timing = timing;
      } else if (timing.total_ms < best_timing.total_ms) {
        best_timing.total_ms = timing.total_ms;
        best_timing.kernel_ms = timing.kernel_ms;
        best_timing.h2d_ms = timing.h2d_ms;
        best_timing.d2h_ms = timing.d2h_ms;
        best_timing.bandwidth_gb_s = timing.bandwidth_gb_s;
      }
    }
    
    print_timing_row(&best_timing);
  }
  
  /* Cleanup */
  CUDA_CHECK(cudaFree(d_A));
  free(h_input);
  free(h_reference);
  free(h_output);
  
  printf("\n✓ Profiling completed\n");
  printf("\nNote: Timing shown is the BEST of %ld repetitions.\n", repetitions);
  printf("H2D = Host-to-Device transfer\n");
  printf("Kernel = Pure GPU computation time\n");
  printf("D2H = Device-to-Host transfer\n");
  printf("BW = Bandwidth calcolato da (2*bytes) / (H2D + D2H)\n");
  
  return EXIT_SUCCESS;
}
