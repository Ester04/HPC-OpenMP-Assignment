/* ESEMPIO PRATICO: Implementazione CUDA Events per timing diretto
   
   Questo file mostra come misurare le performance dei kernel CUDA
   senza nvprof, usando CUDA Events API.
   
   Utile per NVIDIA Jetson dove nvprof ha permessi limitati.
   
   Compile: nvcc -O3 -o timing_example timing_example.cu
   
   Contiene 3 funzioni riusabili:
   1. time_lu_decomposition() - Timing totale (H2D + kernel + D2H)
   2. time_lu_step() - Timing per singolo passo (normalize + update)
   3. measure_bandwidth() - Misura throughput trasferimenti
*/

#include <cuda_runtime.h>
#include <stdio.h>
#include <cfloat>
#include <stdlib.h>

#define CUDA_CHECK(call) \
  do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
      fprintf(stderr, "CUDA error at line %d: %s\n", __LINE__, \
              cudaGetErrorString(err)); \
      exit(EXIT_FAILURE); \
    } \
  } while(0)

/* ========== TIMING STRUCTURES ========== */

struct TimingInfo {
  float h2d_time_ms;      /* Host to device copy time */
  float gpu_kernel_ms;    /* Pure GPU kernel execution time */
  float d2h_time_ms;      /* Device to host copy time */
  float total_time_ms;    /* Total (H2D + kernel + D2H) */
};

struct StepStats {
  int step_number;
  float normalize_ms;     /* Time for normalization step */
  float update_ms;        /* Time for matrix update step */
  float total_step_ms;    /* Total time for one decomposition step */
};

struct BandwidthStats {
  float h2d_bandwidth_gb_s;
  float d2h_bandwidth_gb_s;
  float h2d_time_per_copy_ms;
  float d2h_time_per_copy_ms;
};

/* ========== TIMING UTILITY FUNCTIONS ========== */

/**
 * Measure overall timing including data transfers.
 * 
 * @param d_A           Device matrix (output)
 * @param N             Matrix dimension
 * @param h_A           Host input matrix
 * @param h_result      Host output matrix
 * @param variant       Variant ID (0-3)
 * @return TimingInfo struct with all timing components
 */
static TimingInfo time_lu_decomposition(double *d_A, int N, 
                                        const double *h_A,
                                        double *h_result,
                                        int variant) {
  TimingInfo info = {0, 0, 0, 0};
  
  cudaEvent_t h2d_start, h2d_stop;
  cudaEvent_t kernel_start, kernel_stop;
  cudaEvent_t d2h_start, d2h_stop;
  
  CUDA_CHECK(cudaEventCreate(&h2d_start));
  CUDA_CHECK(cudaEventCreate(&h2d_stop));
  CUDA_CHECK(cudaEventCreate(&kernel_start));
  CUDA_CHECK(cudaEventCreate(&kernel_stop));
  CUDA_CHECK(cudaEventCreate(&d2h_start));
  CUDA_CHECK(cudaEventCreate(&d2h_stop));
  
  size_t bytes = (size_t)N * N * sizeof(double);
  
  /* H2D Transfer timing */
  CUDA_CHECK(cudaEventRecord(h2d_start));
  CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaEventRecord(h2d_stop));
  CUDA_CHECK(cudaEventSynchronize(h2d_stop));
  CUDA_CHECK(cudaEventElapsedTime(&info.h2d_time_ms, h2d_start, h2d_stop));
  
  /* GPU Kernel timing (placeholder - adapt to your kernel call) */
  CUDA_CHECK(cudaEventRecord(kernel_start));
  /* YOUR KERNEL CALL HERE: run_lu(d_A, N, (enum Variant)variant); */
  CUDA_CHECK(cudaEventRecord(kernel_stop));
  CUDA_CHECK(cudaEventSynchronize(kernel_stop));
  CUDA_CHECK(cudaEventElapsedTime(&info.gpu_kernel_ms, kernel_start, kernel_stop));
  
  /* D2H Transfer timing */
  CUDA_CHECK(cudaEventRecord(d2h_start));
  CUDA_CHECK(cudaMemcpy(h_result, d_A, bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaEventRecord(d2h_stop));
  CUDA_CHECK(cudaEventSynchronize(d2h_stop));
  CUDA_CHECK(cudaEventElapsedTime(&info.d2h_time_ms, d2h_start, d2h_stop));
  
  info.total_time_ms = info.h2d_time_ms + info.gpu_kernel_ms + info.d2h_time_ms;
  
  CUDA_CHECK(cudaEventDestroy(h2d_start));
  CUDA_CHECK(cudaEventDestroy(h2d_stop));
  CUDA_CHECK(cudaEventDestroy(kernel_start));
  CUDA_CHECK(cudaEventDestroy(kernel_stop));
  CUDA_CHECK(cudaEventDestroy(d2h_start));
  CUDA_CHECK(cudaEventDestroy(d2h_stop));
  
  return info;
}

/**
 * Measure individual step timing (normalize + update).
 * Requires kernel_normalize and kernel_update to be defined.
 * 
 * @param d_A   Device matrix
 * @param N     Matrix dimension
 * @param step  Current step number (k)
 * @return StepStats struct
 */
static StepStats time_lu_step(double *d_A, int N, int step) {
  StepStats stats = {step, 0, 0, 0};
  
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  
  /* Normalize row k */
  CUDA_CHECK(cudaEventRecord(start));
  
  int threads = 256;
  int blocks = (N - step - 1 + threads - 1) / threads;
  /* kernel_normalize<<<blocks, threads>>>(d_A, step, N); */
  
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaEventElapsedTime(&stats.normalize_ms, start, stop));
  
  /* Update remaining matrix */
  CUDA_CHECK(cudaEventRecord(start));
  
  dim3 block(16, 16);
  dim3 grid((N - step - 1 + block.x - 1) / block.x,
            (N - step - 1 + block.y - 1) / block.y);
  /* kernel_update<<<grid, block>>>(d_A, step, N); */
  
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaEventElapsedTime(&stats.update_ms, start, stop));
  
  stats.total_step_ms = stats.normalize_ms + stats.update_ms;
  
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  
  return stats;
}

/**
 * Measure bandwidth of host-device transfers.
 * 
 * @param d_A        Device pointer
 * @param h_A        Host pointer
 * @param bytes      Data size to transfer
 * @param iterations Number of repetitions for averaging
 * @return BandwidthStats with throughput and timing info
 */
static BandwidthStats measure_bandwidth(double *d_A, double *h_A,
                                        size_t bytes, int iterations) {
  BandwidthStats stats = {0, 0, 0, 0};
  
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  
  /* H2D Warm-up */
  CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaDeviceSynchronize());
  
  /* H2D Measurement */
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iterations; ++i) {
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  
  float h2d_total_ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&h2d_total_ms, start, stop));
  stats.h2d_time_per_copy_ms = h2d_total_ms / iterations;
  stats.h2d_bandwidth_gb_s = (bytes * iterations * 1e-9f) / (h2d_total_ms * 1e-3f);
  
  /* D2H Warm-up */
  CUDA_CHECK(cudaMemcpy(h_A, d_A, bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaDeviceSynchronize());
  
  /* D2H Measurement */
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iterations; ++i) {
    CUDA_CHECK(cudaMemcpy(h_A, d_A, bytes, cudaMemcpyDeviceToHost));
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  
  float d2h_total_ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&d2h_total_ms, start, stop));
  stats.d2h_time_per_copy_ms = d2h_total_ms / iterations;
  stats.d2h_bandwidth_gb_s = (bytes * iterations * 1e-9f) / (d2h_total_ms * 1e-3f);
  
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  
  return stats;
}

/* ========== PRINTING HELPERS ========== */

static void print_timing_info(const TimingInfo *info, const char *variant_name) {
  printf("\n=== Timing: %s ===\n", variant_name);
  printf("  H2D Transfer:    %8.3f ms\n", info->h2d_time_ms);
  printf("  GPU Kernel:      %8.3f ms\n", info->gpu_kernel_ms);
  printf("  D2H Transfer:    %8.3f ms\n", info->d2h_time_ms);
  printf("  -------------------------------------------\n");
  printf("  Total:           %8.3f ms\n", info->total_time_ms);
  
  float overhead_pct = 100.0f * (info->h2d_time_ms + info->d2h_time_ms) 
                      / info->total_time_ms;
  printf("  Overhead (H2D+D2H): %.1f%%\n", overhead_pct);
}

static void print_step_stats(const StepStats *stats) {
  printf("  Step %3d: normalize %7.3f ms, update %7.3f ms, total %7.3f ms\n",
         stats->step_number, stats->normalize_ms, stats->update_ms, 
         stats->total_step_ms);
}

static void print_bandwidth_stats(const BandwidthStats *stats) {
  printf("\n=== Bandwidth ===\n");
  printf("  H2D: %.2f GB/s (%.3f ms/copy)\n", 
         stats->h2d_bandwidth_gb_s, stats->h2d_time_per_copy_ms);
  printf("  D2H: %.2f GB/s (%.3f ms/copy)\n", 
         stats->d2h_bandwidth_gb_s, stats->d2h_time_per_copy_ms);
}

/* ========== EXAMPLE MAIN (TEMPLATE) ========== */

int main(int argc, char **argv) {
  printf("CUDA LU Decomposition - Direct Timing Example\n");
  printf("(This is a template - adapt to your kernel calls)\n\n");
  
  int N = 1024;
  size_t bytes = (size_t)N * N * sizeof(double);
  
  double *h_A = (double *)malloc(bytes);
  double *h_result = (double *)malloc(bytes);
  double *d_A = NULL;
  
  CUDA_CHECK(cudaMalloc(&d_A, bytes));
  
  /* Initialize h_A with your data */
  for (size_t i = 0; i < (size_t)N * N; ++i) {
    h_A[i] = (double)((i + 1) % 1000) / 1000.0;
  }
  
  /* === Measure bandwidth === */
  BandwidthStats bw = measure_bandwidth(d_A, h_A, bytes, 5);
  print_bandwidth_stats(&bw);
  
  /* === Example: Time a variant === */
  TimingInfo timing = time_lu_decomposition(d_A, N, h_A, h_result, 0);
  print_timing_info(&timing, "1d_thread variant");
  
  /* === Example: Time per-step === */
  printf("\n=== Per-Step Timing (N=256) ===\n");
  int small_N = 256;
  double *d_A_small;
  CUDA_CHECK(cudaMalloc(&d_A_small, (size_t)small_N * small_N * sizeof(double)));
  
  CUDA_CHECK(cudaMemcpy(d_A_small, h_A, 
                        (size_t)small_N * small_N * sizeof(double),
                        cudaMemcpyHostToDevice));
  
  float total_normalize = 0, total_update = 0;
  for (int k = 0; k < small_N - 1; ++k) {
    StepStats step = time_lu_step(d_A_small, small_N, k);
    total_normalize += step.normalize_ms;
    total_update += step.update_ms;
    
    if (k < 3 || k >= small_N - 4) {
      print_step_stats(&step);
    } else if (k == 3) {
      printf("  ... (omitted %d steps) ...\n", small_N - 8);
    }
  }
  
  printf("\nAggregate timing (N=%d):\n", small_N);
  printf("  Total normalize: %.3f ms\n", total_normalize);
  printf("  Total update:    %.3f ms\n", total_update);
  printf("  Normalize/Total: %.1f%%\n", 
         100.0f * total_normalize / (total_normalize + total_update));
  
  /* Cleanup */
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_A_small));
  free(h_A);
  free(h_result);
  
  printf("\n✓ Timing example completed successfully\n");
  return EXIT_SUCCESS;
}
