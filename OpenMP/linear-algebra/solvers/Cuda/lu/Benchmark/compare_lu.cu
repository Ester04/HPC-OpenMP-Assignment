/* Programma di confronto: esegue il kernel CPU originale e le quattro
   varianti CUDA sugli stessi dati, misura i tempi e verifica i risultati.
   run_comparison.sh lo compila una volta per ogni dataset di lu.h. */

extern "C" {
#define main lu_original_main
#include "lu.c"
#undef main
}

#define main lu_variants_main
#ifdef LU_BENCH_STREAMS
#include "lu_variants_streams.cu"
#elif defined(LU_BENCH_DEVICE_PIVOT)
#include "lu_variants_device_pivot.cu"
#else
#include "lu_variants.cu"
#endif
#undef main

#include <chrono>
#include <cmath>

typedef std::chrono::steady_clock Clock;

/* Tempo wall-clock monotono, espresso in millisecondi. */
static double milliseconds(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

static int compare_matrices(const double *reference, const double *actual,
                            size_t elements, double *max_abs, double *max_rel) {
  /* La soglia combina errore assoluto e relativo; NaN e infiniti falliscono. */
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
    /* max_rel e' una statistica, non il criterio di superamento. */
    double relative = error / std::fmax(std::fabs(reference[i]), atol);
    if (error > *max_abs) *max_abs = error;
    if (relative > *max_rel) *max_rel = relative;
    if (error > atol + rtol * std::fabs(reference[i])) ok = 0;
  }
  return ok;
}

int main(int argc, char **argv) {
  if (argc != 2 && argc != 4) {
    fprintf(stderr, "Usage: %s repetitions [block_x block_y]\n", argv[0]);
    return EXIT_FAILURE;
  }
  char *end = NULL;
  long repetitions = strtol(argv[1], &end, 10);
  if (*argv[1] == '\0' || *end != '\0' || repetitions < 1 ||
      repetitions > INT_MAX) {
    fprintf(stderr, "Repetitions must be an integer >= 1\n");
    return EXIT_FAILURE;
  }
  int block_x = BLOCK_X;
  int block_y = BLOCK_Y;
  if (argc == 4 &&
      (!parse_positive_int(argv[2], &block_x) ||
       !parse_positive_int(argv[3], &block_y))) {
    fprintf(stderr, "Block dimensions must be positive integers\n");
    return EXIT_FAILURE;
  }
  if (!valid_2d_block(block_x, block_y)) {
    fprintf(stderr, "Invalid 2D block dimensions: %d x %d\n", block_x,
            block_y);
    return EXIT_FAILURE;
  }

  /* N viene selezionato in compilazione tramite il dataset di lu.h. */
  const int n = N;
  const size_t elements = (size_t)n * n;
  const size_t bytes = elements * sizeof(double);
  double *input = (double *)malloc(bytes);
  double *reference = (double *)malloc(bytes);
  double *output = (double *)malloc(bytes);
  if (!input || !reference || !output) {
    fprintf(stderr, "Host allocation failed for N=%d\n", n);
    free(input);
    free(reference);
    free(output);
    return EXIT_FAILURE;
  }

  /* La matrice e' non singolare: l'inizializzazione originale di lu.c
     produce invece una matrice di rango 1, inadatta alla LU senza pivoting. */
  initialize_matrix(input, n);

  /* Warm-up CPU non misurato; ogni ripetizione riparte dalla stessa matrice.
     L'ultima matrice calcolata diventa il riferimento per tutte le GPU. */
  memcpy(reference, input, bytes);
  kernel_lu(n, (double (*)[N])reference); /* lu.c richiede una matrice 2D. */
  for (int r = 1; r <= repetitions; ++r) {
    memcpy(reference, input, bytes);
    Clock::time_point start = Clock::now();
    kernel_lu(n, (double (*)[N])reference);
    Clock::time_point end_time = Clock::now();
    printf("%d,cpu_base,%d,%.6f,,0,0,REFERENCE\n", n, r,
           milliseconds(start, end_time));
  }

  double *device = NULL;
  CUDA_CHECK(cudaMalloc((void **)&device, bytes));
  const enum Variant variants[] = {
    ONE_THREAD_PER_ROW, ONE_BLOCK_PER_ROW, FUSED, TWO_DIMENSIONAL
  };
  const char *names[] = {"1d_thread", "1d_block", "1d_fused", "2d"};
  int all_ok = 1;
  for (int v = 0; v < 4; ++v) {
    /* Warm-up non misurato della variante; run_lu attende il completamento. */
    CUDA_CHECK(cudaMemcpy(device, input, bytes, cudaMemcpyHostToDevice));
    run_lu(device, n, variants[v], block_x, block_y);

    for (int r = 1; r <= repetitions; ++r) {
      /* total_ms include entrambe le copie; kernel_ms include i lanci host
         e l'attesa della GPU, ma non le copie o la verifica. */
      Clock::time_point total_start = Clock::now();
      CUDA_CHECK(cudaMemcpy(device, input, bytes, cudaMemcpyHostToDevice));
      Clock::time_point kernel_start = Clock::now();
      run_lu(device, n, variants[v], block_x, block_y);
      Clock::time_point kernel_end = Clock::now();
      CUDA_CHECK(cudaMemcpy(output, device, bytes, cudaMemcpyDeviceToHost));
      Clock::time_point total_end = Clock::now();

      double max_abs, max_rel;
      int ok = compare_matrices(reference, output, elements, &max_abs, &max_rel);
      if (!ok) all_ok = 0;
      /* Una riga CSV per ripetizione; lo script calcola poi le mediane. */
      printf("%d,%s,%d,%.6f,%.6f,%.17g,%.17g,%s\n", n, names[v], r,
             milliseconds(kernel_start, kernel_end),
             milliseconds(total_start, total_end), max_abs, max_rel,
             ok ? "PASS" : "FAIL");
      fflush(stdout);
    }
  }
  CUDA_CHECK(cudaFree(device));
  free(input);
  free(reference);
  free(output);
  return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
