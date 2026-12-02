# Guida Timing CUDA per LU Solver

## Problema
`nvprof` su NVIDIA Jetson con permessi limitati non raccoglie metriche hardware (`ERR_NVGPUCTRPERM`).

## Soluzione: Timing Diretto nel Codice

### ✅ Già Implementato: Wall-Clock Timing in `compare_lu.cu`

Il file `compare_lu.cu` **usa già timing accurato** con `std::chrono`:

```cpp
Clock::time_point total_start = Clock::now();
CUDA_CHECK(cudaMemcpy(device, input, bytes, cudaMemcpyHostToDevice));  // H2D
Clock::time_point kernel_start = Clock::now();
run_lu(device, n, variants[v]);  // GPU kernel
Clock::time_point kernel_end = Clock::now();
CUDA_CHECK(cudaMemcpy(output, device, bytes, cudaMemcpyDeviceToHost)); // D2H
Clock::time_point total_end = Clock::now();

printf("%d,%s,%d,%.6f,%.6f,...\n", n, names[v], r,
       milliseconds(kernel_start, kernel_end),    // Kernel time
       milliseconds(total_start, total_end),       // Total (include H2D + D2H)
       ...);
```

**Vantaggi:**
- ✓ Accurato al microsecondo
- ✓ Non richiede permessi speciali
- ✓ Funziona su Jetson (già testato)
- ✓ Output CSV parsabile

---

## Opzione 1: CUDA Events (GPU Timing)

Se vuoi misurare **anche il tempo puramente GPU** (senza overhead host):

### File: `lu_variants.cu`

Aggiungi questa funzione:

```cpp
#include <cuda_runtime.h>
#include <stdio.h>

// Misura tempo di esecuzione GPU puro
static float measure_gpu_kernel_time(cudaStream_t stream = 0) {
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  
  CUDA_CHECK(cudaEventRecord(start, stream));
  // ... kernel eseguito qui ...
  CUDA_CHECK(cudaEventRecord(stop, stream));
  CUDA_CHECK(cudaEventSynchronize(stop));
  
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  
  return ms;  // millisecondi
}
```

### Uso Tipico:

```cpp
// Nel loop principale di run_lu():
cudaEvent_t start, stop;
CUDA_CHECK(cudaEventCreate(&start));
CUDA_CHECK(cudaEventCreate(&stop));

for (int k = 0; k < N - 1; ++k) {
  CUDA_CHECK(cudaEventRecord(start));
  
  // Normalize row k
  kernel_normalize<<<blocks, threads>>>(d_A, k, N);
  
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  printf("Normalize step %d: %.6f ms\n", k, ms);
  
  // Update remaining matrix
  CUDA_CHECK(cudaEventRecord(start));
  kernel_update<<<grid, block>>>(d_A, k, N);
  
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  printf("Update step %d: %.6f ms\n", k, ms);
}

CUDA_CHECK(cudaEventDestroy(start));
CUDA_CHECK(cudaEventDestroy(stop));
```

---

## Opzione 2: Misurare Bandwidth Trasferimento

Aggiungi questa funzione per misurare H2D e D2H:

```cpp
static float measure_bandwidth(double *d_A, const double *h_A, 
                                size_t bytes, int iterations,
                                const char *direction) {
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  
  // Warm-up
  if (direction == "H2D") {
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
  } else {
    CUDA_CHECK(cudaMemcpy((void*)h_A, d_A, bytes, cudaMemcpyDeviceToHost));
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  
  // Measure
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iterations; ++i) {
    if (direction == "H2D") {
      CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    } else {
      CUDA_CHECK(cudaMemcpy((void*)h_A, d_A, bytes, cudaMemcpyDeviceToHost));
    }
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  
  float time_per_copy_ms = ms / iterations;
  float bandwidth_gb_s = (bytes * iterations * 1e-9f) / (ms * 1e-3f);
  
  printf("%s: %.3f ms/copy, Bandwidth: %.2f GB/s\n", 
         direction, time_per_copy_ms, bandwidth_gb_s);
  
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  
  return time_per_copy_ms;
}
```

Uso nel main:
```cpp
// Misura una sola volta all'inizio
measure_bandwidth(d_A, h_A, bytes, 5, "H2D");
measure_bandwidth(d_A, h_A, bytes, 5, "D2H");
```

---

## Opzione 3: Statistiche Dettagliate per Kernel

Creare una struttura per tracciare min/max/avg:

```cpp
#include <cfloat>

struct KernelStats {
  const char *name;
  int calls;
  float total_ms;
  float min_ms;
  float max_ms;
};

static void record_kernel_time(cudaEvent_t start, cudaEvent_t stop, 
                                KernelStats *stats) {
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  
  stats->calls++;
  stats->total_ms += ms;
  if (ms < stats->min_ms) stats->min_ms = ms;
  if (ms > stats->max_ms) stats->max_ms = ms;
  
  printf("[%s] %.6f ms\n", stats->name, ms);
}

static void print_kernel_stats(const KernelStats *stats) {
  printf("\n=== %s Statistics ===\n", stats->name);
  printf("  Calls: %d\n", stats->calls);
  printf("  Total: %.3f ms\n", stats->total_ms);
  printf("  Avg: %.3f ms\n", stats->total_ms / stats->calls);
  printf("  Min/Max: %.3f / %.3f ms\n", stats->min_ms, stats->max_ms);
}
```

Uso:
```cpp
KernelStats normalize_stats = {"normalize", 0, 0, FLT_MAX, 0};
KernelStats update_stats = {"update", 0, 0, FLT_MAX, 0};

// Nel loop
record_kernel_time(start, stop, &normalize_stats);
record_kernel_time(start, stop, &update_stats);

// Al termine
print_kernel_stats(&normalize_stats);
print_kernel_stats(&update_stats);
```

---

## Compilazione con Timing

La compilazione rimane la stessa:
```bash
nvcc -O3 -o compare_lu compare_lu.cu
```

Nessun flag speciale necessario.

---

## Output Esperato

Con `run_comparison.sh`, vedrai:
```
N,variant,rep,kernel_ms,total_ms,max_abs,max_rel,status
1024,1d_thread,1,1219.526,1226.932,0.0,0.0,PASS
1024,1d_block,1,341.234,348.772,0.0,0.0,PASS
...
```

Con timing CUDA Events aggiuntivo:
```
Normalize step 0: 0.123456 ms
Update step 0: 2.345678 ms
Normalize step 1: 0.098765 ms
Update step 1: 2.123456 ms
...
```

---

## Confronto Metodi

| Metodo | Vantaggi | Svantaggi |
|--------|----------|-----------|
| **Wall-Clock (chrono)** | ✓ Implementato ✓ Accurato ✓ No permessi | Include overhead host |
| **CUDA Events** | ✓ Tempo GPU puro | Overhead creazione events |
| **nvprof** | ✓ Mettriche hardware | ✗ Richiede permessi GPU (Jetson no) |
| **Nsight Systems** | ✓ Timeline dettagliata | Modifica ambiente |

**Raccomandazione:** Usa **wall-clock (già implementato)** + **CUDA Events (opzionale)** per profiling dettagliato.

---

## Risorse

- [CUDA C Programming Guide - Events](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#events)
- [CUDA Runtime API - cudaEventRecord](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html)
- Existing `compare_lu.cu` per riferimento wall-clock timing

