/* LU senza pivoting: quattro mappature CUDA essenziali.
 *
 * Compilazione: nvcc -O3 -o lu_variants lu_variants.cu
 * Uso:          ./lu_variants [N] [1d_thread|1d_block|1d_fused] [THREADS]
 *               ./lu_variants [N] 2d [BLOCK_X BLOCK_Y]
 */
#include <cuda_runtime.h>

#include <chrono>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const int THREADS = 512;
static const int BLOCK_X = 32;
static const int BLOCK_Y = 8;

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t error = (call);                                                 \
    if (error != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(error),    \
              __FILE__, __LINE__);                                              \
      exit(EXIT_FAILURE);                                                       \
    }                                                                           \
  } while (0)

enum Variant {
  ONE_THREAD_PER_ROW,
  ONE_BLOCK_PER_ROW,
  FUSED,
  TWO_DIMENSIONAL
};

/* Normalize row k: A[k][j] /= A[k][k], for j > k. */
__global__ void normalize_row(double *A, int n, int k) {
  int j = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
  if (j < n) {
    A[(size_t)k * n + j] /= A[(size_t)k * n + k];
  }
}

/* One thread owns a row and walks its columns: warp accesses are strided. */
__global__ void update_one_thread_per_row(double *A, const double *pivot_row,
                                          int n, int k) {
  int i = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    double *row = A + (size_t)i * n;
    double multiplier = row[k];
    for (int j = k + 1; j < n; ++j) {
      row[j] -= multiplier * pivot_row[j];
    }
  }
}

/* One block owns a row; neighboring threads access neighboring columns. */
__global__ void update_one_block_per_row(double *A, const double *pivot_row,
                                         int n, int k) {
  int i = k + 1 + blockIdx.x;
  double *row = A + (size_t)i * n;
  double multiplier = row[k];

  for (int j = k + 1 + threadIdx.x; j < n; j += blockDim.x) {
    row[j] -= multiplier * pivot_row[j];
  }
}

/* As above; block 0 also normalizes the row it just updated (row k+1). */
__global__ void update_and_normalize(double *A, const double *pivot_row,
                                     int n, int k) {
  int i = k + 1 + blockIdx.x;
  double *row = A + (size_t)i * n;
  double multiplier = row[k];

  for (int j = k + 1 + threadIdx.x; j < n; j += blockDim.x) {
    row[j] -= multiplier * pivot_row[j];
  }

  if (blockIdx.x == 0) {
    __syncthreads();
    double pivot = row[k + 1];
    for (int j = k + 2 + threadIdx.x; j < n; j += blockDim.x) {
      row[j] /= pivot;
    }
  }
}

/* One thread owns A[i][j]; x maps to columns for contiguous row-major access. */
__global__ void update_two_dimensional(double *A, const double *pivot_row,
                                       int n, int k) {
  int j = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
  int i = k + 1 + blockIdx.y * blockDim.y + threadIdx.y;

  if (i < n && j < n) {
    size_t index = (size_t)i * n + j;
    A[index] -= A[(size_t)i * n + k] * pivot_row[j];
  }
}

static int parse_variant(const char *name, enum Variant *variant) {
  if (strcmp(name, "1d_thread") == 0) {
    *variant = ONE_THREAD_PER_ROW;
  } else if (strcmp(name, "1d_block") == 0) {
    *variant = ONE_BLOCK_PER_ROW;
  } else if (strcmp(name, "1d_fused") == 0) {
    *variant = FUSED;
  } else if (strcmp(name, "2d") == 0) {
    *variant = TWO_DIMENSIONAL;
  } else {
    return 0;
  }
  return 1;
}

static int parse_positive_int(const char *text, int *value) {
  char *end = NULL;
  long parsed = strtol(text, &end, 10);
  if (*text == '\0' || *end != '\0' || parsed < 1 || parsed > INT_MAX) {
    return 0;
  }
  *value = (int)parsed;
  return 1;
}

static int valid_2d_block(int block_x, int block_y) {
  cudaDeviceProp prop;
  int device;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  return block_x > 0 && block_y > 0 &&
         block_x <= prop.maxThreadsDim[0] &&
         block_y <= prop.maxThreadsDim[1] &&
         (long long)block_x * block_y <= prop.maxThreadsPerBlock;
}

static int valid_1d_block(int threads) {
  cudaDeviceProp prop;
  int device;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  return threads > 0 && threads <= prop.maxThreadsDim[0] &&
         threads <= prop.maxThreadsPerBlock;
}

static void run_lu(double *A, int n, enum Variant variant, int block_x,
                   int block_y, int threads = THREADS,
                   cudaEvent_t start = NULL, cudaEvent_t stop = NULL) {
  if (start != NULL) CUDA_CHECK(cudaEventRecord(start));
  if (variant == FUSED) {
    int columns = n - 1;
    normalize_row<<<columns / threads + (columns % threads != 0), threads>>>(A, n, 0);
    CUDA_CHECK(cudaGetLastError());
  }

  for (int k = 0; k < n - 1; ++k) {
    int remaining = n - k - 1;
    const double *pivot_row = A + (size_t)k * n; // Address of the pivot row on the device

    if (variant != FUSED) {
      normalize_row<<<remaining / threads + (remaining % threads != 0), threads>>>(A, n, k);
      CUDA_CHECK(cudaGetLastError());
    }

    switch (variant) {
    case ONE_THREAD_PER_ROW:
      update_one_thread_per_row<<<remaining / threads + (remaining % threads != 0),
                                  threads>>>(A, pivot_row, n, k);
      break;
    case ONE_BLOCK_PER_ROW:
      update_one_block_per_row<<<remaining, threads>>>(A, pivot_row, n, k);
      break;
    case FUSED:
      update_and_normalize<<<remaining, threads>>>(A, pivot_row, n, k);
      break;
    case TWO_DIMENSIONAL: {
      dim3 block(block_x, block_y);
      dim3 grid(remaining / block_x + (remaining % block_x != 0),
                remaining / block_y + (remaining % block_y != 0));
      update_two_dimensional<<<grid, block>>>(A, pivot_row, n, k);
      break;
    }
    }
    CUDA_CHECK(cudaGetLastError());
  }

  if (stop != NULL) CUDA_CHECK(cudaEventRecord(stop));
  /* The host loop launches each step in order on the default stream. */
  CUDA_CHECK(cudaDeviceSynchronize());
}


/* Diagonal-dominant matrix initialization --> pivot never zero */
static void initialize_matrix(double *A, int n) {
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      A[(size_t)i * n + j] = (i == j) ? (double)n : (double)((i + 2 * j) % 16) / 16.0;
    }
  }
}

int main(int argc, char **argv) {
  int n = 512;
  const char *variant_name = "1d_block";
  int block_x = BLOCK_X;
  int block_y = BLOCK_Y;
  int threads = THREADS;
  enum Variant variant;

  if (argc > 5) {
    fprintf(stderr,
            "Usage: %s [N] [1d_thread|1d_block|1d_fused] [THREADS]\n"
            "       %s [N] 2d [BLOCK_X BLOCK_Y]\n", argv[0], argv[0]);
    return EXIT_FAILURE;
  }
  if (argc > 1) {
    char *end = NULL;
    long parsed_n = strtol(argv[1], &end, 10);
    if (*argv[1] == '\0' || *end != '\0' || parsed_n < 2 || parsed_n > INT_MAX) {
      fprintf(stderr, "N must be an integer >= 2\n");
      return EXIT_FAILURE;
    }
    n = (int)parsed_n;
  }
  if (argc > 2) {
    variant_name = argv[2];
  }
  if (!parse_variant(variant_name, &variant)) {
    fprintf(stderr, "Unknown variant: %s\n", variant_name);
    return EXIT_FAILURE;
  }
  if (variant == TWO_DIMENSIONAL) {
    if (argc == 4 || (argc == 5 &&
        (!parse_positive_int(argv[3], &block_x) ||
         !parse_positive_int(argv[4], &block_y)))) {
      fprintf(stderr, "Specify two positive 2D block dimensions\n");
      return EXIT_FAILURE;
    }
  } else {
    if (argc > 4 || (argc == 4 && !parse_positive_int(argv[3], &threads))) {
      fprintf(stderr, "Specify one positive 1D block size\n");
      return EXIT_FAILURE;
    }
  }
  if (variant == TWO_DIMENSIONAL && !valid_2d_block(block_x, block_y)) {
    fprintf(stderr, "Invalid 2D block dimensions: %d x %d\n", block_x,
            block_y);
    return EXIT_FAILURE;
  }
  if (!valid_1d_block(threads)) {
    fprintf(stderr, "Invalid 1D block size: %d\n", threads);
    return EXIT_FAILURE;
  }

  size_t size_n = (size_t)n;
  if (size_n > (size_t)-1 / size_n / sizeof(double)) {
    fprintf(stderr, "Matrix size is too large\n");
    return EXIT_FAILURE;
  }
  size_t bytes = size_n * size_n * sizeof(double);
  double *host_A = (double *)malloc(bytes);
  double *device_A = NULL;
  if (host_A == NULL) {
    fprintf(stderr, "Host allocation failed\n");
    return EXIT_FAILURE;
  }

  initialize_matrix(host_A, n);
  CUDA_CHECK(cudaMalloc((void **)&device_A, bytes));
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  typedef std::chrono::steady_clock Clock;
  Clock::time_point total_start = Clock::now();
  CUDA_CHECK(cudaMemcpy(device_A, host_A, bytes, cudaMemcpyHostToDevice));

  Clock::time_point kernel_start = Clock::now();
  run_lu(device_A, n, variant, block_x, block_y, threads, start, stop);
  Clock::time_point kernel_end = Clock::now();
  CUDA_CHECK(cudaMemcpy(host_A, device_A, bytes, cudaMemcpyDeviceToHost));
  Clock::time_point total_end = Clock::now();
  float gpu_ms;
  CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, start, stop));
  double host_kernel_ms =
      std::chrono::duration<double, std::milli>(kernel_end - kernel_start).count();
  double host_total_ms =
      std::chrono::duration<double, std::milli>(total_end - total_start).count();

  printf("%s completed for N=%d (A[1][1]=%.6f)\n", variant_name, n, host_A[n + 1]);
  printf("TIMING,%.6f,%.6f,%.6f\n", host_kernel_ms, host_total_ms, gpu_ms);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(device_A));
  free(host_A);
  return EXIT_SUCCESS;
}
