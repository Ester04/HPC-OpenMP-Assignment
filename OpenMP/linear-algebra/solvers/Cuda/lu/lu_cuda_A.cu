/* lu_cuda_A.cu - LU senza pivoting su GPU, parte A: parallelismo dei dati 1D e 2D.
 *
 * Compilazione (scegli l'architettura della tua GPU; Jetson Nano = sm_53):
 *   nvcc -O3 -arch=sm_53 -o lu_cuda lu_cuda_A.cu          # esempio Jetson Nano
 *   nvcc -O3 -arch=native -o lu_cuda lu_cuda_A.cu         # CUDA >= 11.6, GPU del PC
 *   opzione: -DUSE_RECIP  usa il reciproco del pivot (idea della v3 OpenMP)
 *
 * Uso:   ./lu_cuda N REPS [MODE] [TPB BX BY]
 *   N     dimensione della matrice (default 1024)
 *   REPS  ripetizioni per variante (default 3); si riporta la mediana
 *   MODE  all (default) | 1d_thread | 1d_block | 1d_fused | 2d | sweep
 *   TPB   thread per blocco per le varianti 1D (default 128)
 *   BX BY forma del blocco per la variante 2D (default 32 8)
 *   Output: righe CSV su stdout, informazioni su stderr.
 *
 * Algoritmo (uguale al kernel seriale del progetto, senza pivoting):
 *   per k = 0..N-2:  1) riga k: A[k][j] /= A[k][k]   (j > k)
 *                    2) per ogni i > k, j > k:  A[i][j] -= A[i][k] * A[k][j]
 * Il ciclo su k resta sull'host: i lanci successivi nello stesso stream si eseguono in ordine,
 * quindi non servono sincronizzazioni esplicite tra i passi.
 *
 * Varianti:
 *   1d_thread  1D: un thread per RIGA i, che scorre le colonne. Gli accessi dei thread di un warp
 *              sono a distanza N elementi: NON coalesced (e' la variante da usare come caso negativo).
 *   1d_block   1D: un blocco per riga, i thread del blocco scorrono le colonne j (coalesced).
 *   1d_fused   come 1d_block, ma la normalizzazione della riga k+1 e' fatta dal blocco che la aggiorna,
 *              cosi' si lancia un solo kernel per passo (meta' dei lanci).
 *   2d         2D: un thread per elemento (i, j), griglia e blocchi bidimensionali.
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Controllo errori CUDA */
#define CK(x)                                                                          \
  do {                                                                                 \
    cudaError_t e_ = (x);                                                              \
    if (e_ != cudaSuccess) {                                                           \
      fprintf(stderr, "Errore CUDA: %s (%s:%d)\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      exit(1);                                                                         \
    }                                                                                  \
  } while (0)

/* ------------------------------------------------------------------------- kernel */

/* Fase 1: normalizza la riga k a destra del pivot. Griglia 1D, un thread per colonna j. */
__global__ void k_normalize(double *__restrict__ A, int n, int k) {
  int j = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
  if (j < n) {
    A[(size_t)k * n + j] /= A[(size_t)k * n + k];
  }
}

/* Fase 2, 1D "un thread per riga". Ak = puntatore alla riga k (sola lettura). */
__global__ void k_update_1d_thread(double *__restrict__ A, const double *__restrict__ Ak, int n, int k) {
  int i = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double *Ai = A + (size_t)i * n;
  const double aik = Ai[k];     //caricato una volta per riga (hoisting)
  for (int j = k + 1; j < n; j++) Ai[j] -= aik * Ak[j];
}

/* Fase 2, 1D "un blocco per riga": i thread del blocco si dividono le colonne. */
__global__ void k_update_1d_block(double *__restrict__ A, const double *__restrict__ Ak, int n, int k) {
  int i = k + 1 + blockIdx.x;
  double *Ai = A + (size_t)i * n;
  const double aik = Ai[k];
  for (int j = k + 1 + threadIdx.x; j < n; j += blockDim.x) Ai[j] -= aik * Ak[j];
}

/* Come sopra, e in piu' il blocco 0 (riga k+1) normalizza la propria riga per il passo successivo. */
__global__ void k_update_1d_fused(double *__restrict__ A, const double *__restrict__ Ak, int n, int k) {
  int i = k + 1 + blockIdx.x;
  double *Ai = A + (size_t)i * n;
  const double aik = Ai[k];
  for (int j = k + 1 + threadIdx.x; j < n; j += blockDim.x) Ai[j] -= aik * Ak[j];
  if (blockIdx.x == 0) { /* condizione uniforme per tutto il blocco: __syncthreads() e' lecito */
    __syncthreads(); //Il blocco possiede l'intera riga, quindi basta __syncthreads(): tutti i suoi thread hanno finito l'aggiornamento (pivot A[k+1][k+1] compreso) prima che qualcuno lo usi.
    const double piv = Ai[k + 1];
    //const double inv = (double)1 / piv;
    //for (int j = k + 2 + threadIdx.x; j < n; j += blockDim.x) Ai[j] *= inv;
    for (int j = k + 2 + threadIdx.x; j < n; j += blockDim.x) Ai[j] /= piv;
  }
}

/* Fase 2, 2D: un thread per elemento (i, j). Gli indici j consecutivi stanno su threadIdx.x. */
__global__ void k_update_2d(double *__restrict__ A, const double *__restrict__ Ak, int n, int k) {
  int j = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
  int i = k + 1 + blockIdx.y * blockDim.y + threadIdx.y;
  if (i < n && j < n) A[(size_t)i * n + j] -= A[(size_t)i * n + k] * Ak[j];
}

/* ------------------------------------------------------------------------- host */

enum Var { V_1D_THREAD = 0, V_1D_BLOCK, V_1D_FUSED, V_2D, V_COUNT };
static const char *VNAME[V_COUNT] = {"1d_thread", "1d_block", "1d_fused", "2d"};
struct Cfg { int tpb, bx, by; };
static Cfg cfg = {128, 32, 8};

static void run_lu(Var v, double *dA, int n) {
  const int NT = 256; /* thread per blocco della normalizzazione */
  if (v == V_1D_FUSED && n > 1) { /* la riga 0 va normalizzata prima del primo passo */
    dim3 g((n - 1 + NT - 1) / NT), b(NT);
    k_normalize<<<g, b>>>(dA, n, 0);
  }
  for (int k = 0; k < n - 1; k++) {
    int m = n - k - 1; /* righe e colonne ancora da aggiornare */
    const double *Ak = dA + (size_t)k * n;
    if (v == V_1D_THREAD) {
      dim3 gn((m + NT - 1) / NT), bn(NT);
      k_normalize<<<gn, bn>>>(dA, n, k);
      dim3 g((m + cfg.tpb - 1) / cfg.tpb), b(cfg.tpb);
      k_update_1d_thread<<<g, b>>>(dA, Ak, n, k);
    } else if (v == V_1D_BLOCK) {
      dim3 gn((m + NT - 1) / NT), bn(NT);
      k_normalize<<<gn, bn>>>(dA, n, k);
      dim3 g(m), b(cfg.tpb);
      k_update_1d_block<<<g, b>>>(dA, Ak, n, k);
    } else if (v == V_1D_FUSED) {
      dim3 g(m), b(cfg.tpb);
      k_update_1d_fused<<<g, b>>>(dA, Ak, n, k);
    } else {
      dim3 gn((m + NT - 1) / NT), bn(NT);
      k_normalize<<<gn, bn>>>(dA, n, k);
      dim3 g((m + cfg.bx - 1) / cfg.bx, (m + cfg.by - 1) / cfg.by), b(cfg.bx, cfg.by);
      k_update_2d<<<g, b>>>(dA, Ak, n, k);
    }
  }
}

/* lu.c inizializza una matrice di rango 1; qui usiamo una matrice diagonale
   dominante per evitare pivot nulli nell'algoritmo senza pivoting. */
static void init_matrix(double *A, int n) {
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) A[(size_t)i * n + j] = (double)((i + 2 * j) % 16) / 16;
  for (int i = 0; i < n; i++) A[(size_t)i * n + i] = (double)n;
}

static void lu_host(double *A, int n) { /* riferimento seriale */
  for (int k = 0; k < n; k++) {
    for (int j = k + 1; j < n; j++)
      A[(size_t)k * n + j] /= A[(size_t)k * n + k];

    for (int i = k + 1; i < n; i++)
      for (int j = k + 1; j < n; j++) A[(size_t)i * n + j] -= A[(size_t)i * n + k] * A[(size_t)k * n + j];
  }
}

static int cmp_d(const void *a, const void *b) { 
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
// Esegue REPS volte la variante e stampa una riga CSV. hRef != NULL: confronta con il riferimento.
static void bench(Var v, double *dA, const double *hInit, double *hOut, const double *hRef, int n, int reps) {
  size_t bytes = (size_t)n * n * sizeof(double);
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  double *ts = (double *)malloc(reps * sizeof(double));
  double maxerr = -1;
  int bad = 0;
  for (int r = 0; r < reps; r++) {
    CK(cudaMemcpy(dA, hInit, bytes, cudaMemcpyHostToDevice));
    CK(cudaEventRecord(e0, 0));
    run_lu(v, dA, n);
    CK(cudaEventRecord(e1, 0));
    CK(cudaEventSynchronize(e1));
    CK(cudaGetLastError());
    float ms;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    ts[r] = ms;
    if (r == 0 && hRef) {
      CK(cudaMemcpy(hOut, dA, bytes, cudaMemcpyDeviceToHost));
      maxerr = 0;
      for (size_t i = 0; i < (size_t)n * n; i++) {
        double e = fabs(hOut[i] - hRef[i]);
        if (e != e || e > 1e300) bad = 1; /* NaN o Inf */
        else if (e > maxerr) maxerr = e;
      }
    }
  }
  double tmin = 1e300;
  for (int r = 0; r < reps; r++) if (ts[r] < tmin) tmin = ts[r];
  qsort(ts, reps, sizeof(double), cmp_d);   // Ordina i tempi per trovare la mediana
  double tmed = ts[reps / 2];
  double flops = 2.0 / 3.0 * (double)n * n * n;
  double elems = (double)n * n * n / 3.0;
  long launches = (v == V_1D_FUSED) ? n : 2L * (n - 1);
  const char *status = !hRef ? "unchecked" : (bad || maxerr > 1e-9) ? "FAIL" : "OK";
  printf("%s,%d,%d,%d,%d,%d,%.4f,%.4f,%.3f,%.2f,%ld,%.3g,%s\n", VNAME[v], n, cfg.tpb, cfg.bx, cfg.by, reps,
         tmed, tmin, flops / (tmed * 1e6), 16.0 * elems / (tmed * 1e6), launches, maxerr, status);
  fflush(stdout);
  free(ts);
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
}

/* Banda di riferimento: copia device-to-device (legge + scrive). */
static void bandwidth_ref(void) {
  size_t bytes = (size_t)128 << 20;
  void *a = NULL, *b = NULL;
  if (cudaMalloc(&a, bytes) != cudaSuccess || cudaMalloc(&b, bytes) != cudaSuccess) {
    cudaGetLastError();
    fprintf(stderr, "bandwidth_ref: memoria insufficiente, salto\n");
    return;
  }
  CK(cudaMemset(a, 1, bytes));
  CK(cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice)); /* riscaldamento */
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  CK(cudaEventRecord(e0, 0));
  for (int i = 0; i < 10; i++) CK(cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice));
  CK(cudaEventRecord(e1, 0));
  CK(cudaEventSynchronize(e1));
  float ms;
  CK(cudaEventElapsedTime(&ms, e0, e1));
  printf("# bandwidth_ref_GBs (copia D2D, legge+scrive),%.1f\n", 2.0 * 10 * bytes / (ms * 1e6));
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  CK(cudaFree(a));
  CK(cudaFree(b));
}

static int valid_cfg(int maxthreads) {
  return cfg.tpb >= 1 && cfg.tpb <= maxthreads && cfg.bx >= 1 && cfg.by >= 1 && cfg.bx * cfg.by <= maxthreads;
}

int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 1024;
  int reps = argc > 2 ? atoi(argv[2]) : 3;
  const char *mode = argc > 3 ? argv[3] : "all";
  if (argc > 4) cfg.tpb = atoi(argv[4]);
  if (argc > 5) cfg.bx = atoi(argv[5]);
  if (argc > 6) cfg.by = atoi(argv[6]);
  if (n < 2 || reps < 1) { fprintf(stderr, "N >= 2 e REPS >= 1\n"); return 1; }

  int dev = 0;
  CK(cudaGetDevice(&dev));
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, dev));
  int memclk = 0, bus = 0;
  cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, dev);
  cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev);
  fprintf(stderr, "GPU: %s, sm_%d%d, %d SM, banda teorica ~%.1f GB/s (clock memoria %d kHz, bus %d bit)\n", p.name,
          p.major, p.minor, p.multiProcessorCount, 2.0 * memclk * 1e3 * (bus / 8.0) / 1e9, memclk, bus);
  if (!valid_cfg(p.maxThreadsPerBlock)) {
    fprintf(stderr, "configurazione non valida (max %d thread per blocco)\n", p.maxThreadsPerBlock);
    return 1;
  }

  size_t bytes = (size_t)n * n * sizeof(double);
  double *hInit = (double *)malloc(bytes), *hOut = (double *)malloc(bytes), *hRef = NULL;
  if (!hInit || !hOut) { fprintf(stderr, "memoria host insufficiente\n"); return 1; }
  init_matrix(hInit, n);
  int sweep = !strcmp(mode, "sweep");
  if (n <= 1500 && !sweep) { /* verifica solo per N piccoli: il riferimento seriale e' O(N^3) */
    hRef = (double *)malloc(bytes);
    memcpy(hRef, hInit, bytes);
    lu_host(hRef, n);
  }
  double *dA = NULL;
  CK(cudaMalloc(&dA, bytes));
  CK(cudaFree(0)); /* crea il contesto prima di misurare */

  bandwidth_ref();
  printf("variant,N,tpb,bx,by,reps,t_ms_median,t_ms_min,gflops,traffic_est_GBs,launches,maxerr,status\n");

  if (sweep) {
    int tpbs[] = {32, 64, 128, 256, 512, 1024};
    int shapes[][2] = {{32, 1}, {32, 4}, {32, 8}, {32, 16}, {16, 16}, {16, 8}, {8, 8}, {64, 4}, {128, 2}};
    Cfg save = cfg;
    for (int v = V_1D_THREAD; v <= V_1D_FUSED; v++)
      for (unsigned t = 0; t < sizeof(tpbs) / sizeof(tpbs[0]); t++) {
        cfg.tpb = tpbs[t];
        if (valid_cfg(p.maxThreadsPerBlock)) bench((Var)v, dA, hInit, hOut, NULL, n, reps);
      }
    cfg = save;
    for (unsigned s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
      cfg.bx = shapes[s][0];
      cfg.by = shapes[s][1];
      if (valid_cfg(p.maxThreadsPerBlock)) bench(V_2D, dA, hInit, hOut, NULL, n, reps);
    }
  } else {
    int ran = 0;
    for (int v = 0; v < V_COUNT; v++)
      if (!strcmp(mode, "all") || !strcmp(mode, VNAME[v])) {
        bench((Var)v, dA, hInit, hOut, hRef, n, reps);
        ran = 1;
      }
    if (!ran) { fprintf(stderr, "MODE sconosciuto: %s\n", mode); return 1; }
  }
  CK(cudaFree(dA));
  free(hInit); free(hOut); free(hRef);
  return 0;
}
