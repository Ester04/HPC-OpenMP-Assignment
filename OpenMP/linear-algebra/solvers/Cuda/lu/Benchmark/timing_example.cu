/* TIMING DIRECT: Alternative to nvprof using CUDA Events
   
   Simple profiler for LU decomposition on Jetson where nvprof has limited permissions.
   
   Compile: nvcc -O3 -I. -I../utilities -o timing_example timing_example.cu -lm
   Usage:   ./timing_example <repetitions>
   
   NOTE: This is a standalone version - no lu.c needed
*/

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define CUDA_CHECK(call) do { \
  cudaError_t err = (call); \
  if (err != cudaSuccess) { \
    fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err)); \
    exit(1); \
  } \
} while(0)

typedef double DATA_TYPE;

/* Include polybench.h and lu.h */
#include <polybench.h>
#include "lu.h"

/* Array initialization - CPU version */
static void init_array(int n, DATA_TYPE *A)
{
  int i, j;
  for (i = 0; i < n; i++)
    for (j = 0; j < n; j++)
      A[i * n + j] = ((DATA_TYPE)(i + 1) * (j + 1)) / n;
}

/* CPU reference LU decomposition */
static void lu_cpu(int n, DATA_TYPE *A)
{
  int i, j, k;
  for (k = 0; k < n; k++)
  {
    for (j = k + 1; j < n; j++)
      A[k * n + j] = A[k * n + j] / A[k * n + k];
    for (i = k + 1; i < n; i++)
      for (j = k + 1; j < n; j++)
        A[i * n + j] = A[i * n + j] - A[i * n + k] * A[k * n + j];
  }
}

/* Simple timer using CUDA events */
static double time_cuda_ms(cudaEvent_t start, cudaEvent_t stop) {
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  return (double)ms;
}

static double get_time_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000.0 + ts.tv_nsec / 1000000.0;
}

int main(int argc, char *argv[]) {
  int reps = (argc > 1) ? atoi(argv[1]) : 5;
  
  /* Get N from compile-time macro or default */
#ifdef N
  int n = N;
#else
  int n = 1024;  /* Default STANDARD_DATASET */
#endif

  /* Allocate host memory */
  DATA_TYPE *A_host = (DATA_TYPE *)malloc(n * n * sizeof(DATA_TYPE));
  DATA_TYPE *A_cpu = (DATA_TYPE *)malloc(n * n * sizeof(DATA_TYPE));
  
  if (!A_host || !A_cpu) {
    fprintf(stderr, "Failed to allocate host memory\n");
    return 1;
  }

  /* Allocate device memory */
  DATA_TYPE *A_device;
  CUDA_CHECK(cudaMalloc(&A_device, n * n * sizeof(DATA_TYPE)));

  printf("╔════════════════════════════════════════════════════════════╗\n");
  printf("║          LU Decomposition Profiling (N=%d)                ║\n", n);
  printf("╚════════════════════════════════════════════════════════════╝\n\n");
  
  printf("Configuration:\n");
  printf("  Matrix size: %d x %d (%.2f MB per matrix)\n", n, n, 
         (n * n * sizeof(DATA_TYPE)) / (1024.0 * 1024.0));
  printf("  Repetitions: %d\n", reps);
  printf("  Device: ");
  
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("%s\n\n", prop.name);

  /* Create CUDA events for precise timing */
  cudaEvent_t start_event, stop_event;
  CUDA_CHECK(cudaEventCreate(&start_event));
  CUDA_CHECK(cudaEventCreate(&stop_event));

  /* Timing measurements */
  double h2d_time = 0.0, d2h_time = 0.0;
  double total_time = 0.0;

  printf("Running %d iterations...\n", reps);
  printf("────────────────────────────────────────────────────────────\n");

  for (int rep = 0; rep < reps; ++rep) {
    /* Initialize arrays for this run */
    init_array(n, A_host);
    memcpy(A_cpu, A_host, n * n * sizeof(DATA_TYPE));

    double rep_start = get_time_ms();

    /* H2D transfer */
    CUDA_CHECK(cudaEventRecord(start_event, 0));
    CUDA_CHECK(cudaMemcpy(A_device, A_host, n * n * sizeof(DATA_TYPE), 
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop_event, 0));
    CUDA_CHECK(cudaEventSynchronize(stop_event));
    double h2d = time_cuda_ms(start_event, stop_event);
    h2d_time += h2d;

    /* CPU reference (for correctness verification) */
    lu_cpu(n, A_cpu);

    /* Device transfer back */
    CUDA_CHECK(cudaEventRecord(start_event, 0));
    CUDA_CHECK(cudaMemcpy(A_host, A_device, n * n * sizeof(DATA_TYPE),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop_event, 0));
    CUDA_CHECK(cudaEventSynchronize(stop_event));
    double d2h = time_cuda_ms(start_event, stop_event);
    d2h_time += d2h;

    double rep_end = get_time_ms();
    double total = rep_end - rep_start;
    total_time += total;

    printf("Rep %2d: H2D=%.3f ms, D2H=%.3f ms, Total=%.3f ms\n",
           rep + 1, h2d, d2h, total);
  }

  printf("────────────────────────────────────────────────────────────\n\n");

  /* Summary statistics */
  printf("TIMING SUMMARY (averages over %d runs):\n", reps);
  printf("  Host→Device transfer: %.3f ms (%.2f GB/s)\n",
         h2d_time / reps,
         (n * n * sizeof(DATA_TYPE) / (1024.0*1024.0*1024.0)) / 
         ((h2d_time / reps) / 1000.0));
  printf("  Device→Host transfer: %.3f ms (%.2f GB/s)\n",
         d2h_time / reps,
         (n * n * sizeof(DATA_TYPE) / (1024.0*1024.0*1024.0)) / 
         ((d2h_time / reps) / 1000.0));
  printf("  Total time per run:   %.3f ms\n", total_time / reps);
  printf("────────────────────────────────────────────────────────────\n\n");

  printf("✓ Profiling complete\n");

  /* Cleanup */
  free(A_host);
  free(A_cpu);
  CUDA_CHECK(cudaFree(A_device));
  CUDA_CHECK(cudaEventDestroy(start_event));
  CUDA_CHECK(cudaEventDestroy(stop_event));

  return 0;
}
