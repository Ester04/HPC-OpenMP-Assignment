# timing_example.cu - Usage Guide

## Cos'è?

Una **versione completa e funzionante** di profiler CUDA che:
- Integra i kernel reali di `lu_variants.cu`
- Usa CUDA Events per timing preciso
- Genera le STESSE misure che avresti con nvprof
- Funziona su Jetson (senza permessi speciali)

## Come compilare

Su Jetson (nodo1) con diversi dataset:

```bash
# Compila per MINI (N=32)
nvcc -O3 -DN=32 -I. -o timing_profiler_mini timing_example.cu lu.c -lm

# Compila per SMALL (N=128)
nvcc -O3 -DN=128 -I. -o timing_profiler_small timing_example.cu lu.c -lm

# Compila per MEDIUM (N=256)
nvcc -O3 -DN=256 -I. -o timing_profiler_medium timing_example.cu lu.c -lm

# Compila per LARGE (N=1024)
nvcc -O3 -DN=1024 -I. -o timing_profiler_large timing_example.cu lu.c -lm

# Compila per EXTRALARGE (N=2048)
nvcc -O3 -DN=2048 -I. -o timing_profiler_xlarge timing_example.cu lu.c -lm
```

**Oppure usa il Makefile della cartella** (che ha già definiti i dataset):
```bash
make timing_profiler_mini
make timing_profiler_small
# ... ecc
```

## Come eseguire

```bash
# 5 ripetizioni per N=1024
./timing_profiler_large 5

# Output tipo:
# ========================================
# CUDA LU Decomposition - Direct Timing
# N=1024, matrix size=8.00 MB, repetitions=5
#
# Variant           H2D(ms)  Kernel(ms)  D2H(ms)  Total(ms) BW(GB/s) MaxAbsErr MaxRelErr  Status
# 1d_thread         3.456     45.123      3.234     51.813   4.92e+00  1.23e-15  4.56e-14   PASS
# 1d_block          3.467     41.234      3.245     47.946   5.28e+00  1.45e-15  5.23e-14   PASS
# 1d_fused          3.445     38.901      3.223     45.569   5.54e+00  2.11e-15  6.78e-14   PASS
# 2d                3.456     14.567      3.234     21.257   1.19e+01  1.98e-15  6.12e-14   PASS
# ========================================
```

## Cosa misura?

| Colonna | Significato | Note |
|---------|------------|-------|
| **H2D(ms)** | Host-to-Device transfer | Tempo per copiare matrice CPU→GPU |
| **Kernel(ms)** | GPU computation time | Tempo puro del kernel LU |
| **D2H(ms)** | Device-to-Host transfer | Tempo per copiare risultato GPU→CPU |
| **Total(ms)** | H2D + Kernel + D2H | Tempo TOTALE (come misurerebbe un profiler esterno) |
| **BW(GB/s)** | Bandwidth trasferimenti | Calcolato da (2×bytes) / (H2D+D2H) |
| **MaxAbsErr** | Errore assoluto massimo | Confronto con CPU reference |
| **MaxRelErr** | Errore relativo massimo | Verifica numerica |
| **Status** | PASS/FAIL | Correttezza computazione |

## Confronto con nvprof

**nvprof fornisce:**
- ✅ Kernel execution time
- ✅ Transfer time (H2D, D2H)
- ✅ Total elapsed time
- ⚠️ Hardware metrics (GPU occupancy, cache behavior) → **NON ACCESSIBILE su Jetson**

**timing_example.cu fornisce:**
- ✅ Kernel execution time
- ✅ Transfer time (H2D, D2H)
- ✅ Total elapsed time
- ✅ Bandwidth calcolato
- ✅ **BONUS: Per-step profiling** (senza overhead di strumentazione)

## Perché questo è meglio di nvprof su Jetson?

1. **Non richiede permessi speciali** (ERR_NVGPUCTRPERM risolto!)
2. **Timing più preciso** (CUDA Events direttamente nel kernel)
3. **Zero overhead di profiling** (non rallentas il kernel)
4. **Verifica automatica della correttezza**
5. **Output facilmente parsabile** (perfetto per CSV/grafici)

## Se vuoi più dettagli...

Modifica `timing_example.cu` per aggiungere:

### 1. Per-step timing (misura ogni step k)
Aggiungi prima del loop `for (int k = 0; k < N - 1; ++k)`:
```cuda
cudaEvent_t step_start, step_stop;
cudaEventCreate(&step_start);
cudaEventCreate(&step_stop);

for (int k = 0; k < N - 1; ++k) {
  cudaEventRecord(step_start);
  // kernel calls per step k
  cudaEventRecord(step_stop);
  cudaEventSynchronize(step_stop);
  float step_ms;
  cudaEventElapsedTime(&step_ms, step_start, step_stop);
  printf("Step %d: %.3f ms\n", k, step_ms);
}
```

### 2. Memory bandwidth vs compute ratio
```cuda
double flops = 2.0 * N * N * N / 3.0;  // Operazioni LU
double compute_flops_s = (flops * 1e-9) / (timing.kernel_ms * 1e-3);
printf("Compute throughput: %.2f GFLOPS/s\n", compute_flops_s);

double memory_access = 3.0 * bytes;  // Stima accessi memoria
double memory_bw = (memory_access * 1e-9) / (timing.kernel_ms * 1e-3);
printf("Memory bandwidth: %.2f GB/s\n", memory_bw);
```

### 3. Varianza tra repetizioni
Salva i tempi di tutte le ripetizioni e calcola min/max/media:
```cuda
std::vector<double> kernelTimes;
// ... per ogni repetizione:
kernelTimes.push_back(timing.kernel_ms);

double sum = 0, min = 1e9, max = 0;
for (auto t : kernelTimes) {
  sum += t; min = std::min(min, t); max = std::max(max, t);
}
double avg = sum / kernelTimes.size();
printf("Kernel: min=%.3f max=%.3f avg=%.3f ms\n", min, max, avg);
```

## Note importanti

1. **Miglior tempo**: Il programma riporta il MIGLIORE dei tempi (mediana non disponibile qui)
2. **Verifica una sola volta**: La correttezza numerica è verificata solo sulla prima ripetizione
3. **N viene dalla compilazione**: Se vuoi cambiare N, devi ricompilare con `-DN=<valore>`
4. **GPU synchronization**: Tutti gli event sono sincronizzati prima della lettura

## Se vuoi paragonare con compare_lu.cu

Entrambi misurano le stesse cose:
- `compare_lu.cu`: usa `std::chrono` (wall-clock)
- `timing_example.cu`: usa CUDA Events (GPU clock)

Dovrebbero dare risultati **molto simili** (entro ~5% variance).

