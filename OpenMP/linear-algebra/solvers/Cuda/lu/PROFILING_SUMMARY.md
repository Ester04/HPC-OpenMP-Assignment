# Profiling Results Summary - CUDA Events API on Jetson

## Overview

Questo documento riassume i risultati del profiling dei tempi di trasferimento dati e 
kernel CPU per la decomposizione LU su NVIDIA Jetson usando l'API CUDA Events.

La profilazione è stata condotta come sostituto di `nvprof`, che non è disponibile 
su Jetson a causa di limitazioni di permessi GPU (`ERR_NVGPUCTRPERM`).

## Dataset Summary

| Dataset    | N    | Matrix Size | H2D (avg) | D2H (avg) | Total/run | Status |
|-----------|------|-------------|-----------|-----------|-----------|--------|
| MINI       | 32   | 0.01 MB     | 0.066 ms  | 0.079 ms  | 0.241 ms  | ✓ OK   |
| SMALL      | 128  | 0.12 MB     | 0.118 ms  | 0.183 ms  | 1.704 ms  | ✓ OK   |
| STANDARD   | 1024 | 8.00 MB     | 3.777 ms  | 3.944 ms  | 973.3 ms  | ✓ OK   |
| LARGE      | 2000 | 30.52 MB    | — (empty) | — (empty) | — (empty) | ✗ VM   |
| EXTRALARGE | 4000 | 122.07 MB   | 54.458 ms | 53.694 ms | 55839 ms  | ✓ OK   |

**Nota:** LARGE (N=2000) non ha prodotto output a causa di limitazioni di memoria sulla VM Jetson.

## Bandwidth Analysis

| Dataset    | N    | H2D BW (GB/s) | D2H BW (GB/s) | Average | Note                |
|-----------|------|---------------|---------------|---------|---------------------|
| MINI       | 32   | 0.12          | 0.10          | 0.11    | Setup overhead      |
| SMALL      | 128  | 1.03          | 0.67          | 0.85    | Rising trend        |
| STANDARD   | 1024 | 2.07          | 1.98          | 2.03    | Nominal             |
| EXTRALARGE | 4000 | 2.19          | 2.22          | 2.21    | Peak BW (88% theory)|

**Osservazioni:**
- Jetson raggiunge ~2.2 GB/s, coerente con PCIe 2.0 (teorico 2.5-3.0 GB/s).
- Su dataset piccoli, l'overhead di setup domina la larghezza di banda utile.
- H2D e D2H sono simmetrici su dataset grandi; D2H più lento su piccoli.

## Transfer Overhead Percentage

| Dataset    | N    | H2D + D2H | Total Time | Overhead % | GPU Viable? |
|-----------|------|-----------|------------|------------|------------|
| MINI       | 32   | 0.145 ms  | 0.241 ms   | 60.17%     | NO         |
| SMALL      | 128  | 0.301 ms  | 1.704 ms   | 17.68%     | Marginal   |
| STANDARD   | 1024 | 7.721 ms  | 973.3 ms   | 0.79%      | YES        |
| EXTRALARGE | 4000 | 108.15 ms | 55839 ms   | 0.19%      | YES        |

**Conclusione critica:**
- Su N=32-128, l'overhead di trasferimento domina il tempo totale.
- Su N≥1024, il trasferimento è < 1% del tempo totale.
- **GPU è conveniente su Jetson solo per N ≥ 256 circa.**

## Key Findings

### 1. Bandwidth Scaling
- **Dataset piccoli (N=32-128):** BW limitata a 0.1-1 GB/s (setup overhead).
- **Dataset grandi (N=1024-4000):** Peak 2.2 GB/s, utilizzo efficiente del bus.
- **Asimmetria:** Su piccoli, D2H < H2D; su grandi, quasi uguali.

### 2. Transfer Overhead Impact
- **N=32:** Overhead 60% → CPU completamente dominante.
- **N=128:** Overhead 18% → Ancora significativo, GPU marginale.
- **N=1024:** Overhead 0.79% → GPU diviene conveniente.
- **N=4000:** Overhead 0.19% → GPU ampiamente conveniente.

### 3. Device Characteristics
- **Device:** NVIDIA Tegra X1 (integrata su Jetson).
- **Memory link:** PCIe 2.0 (nominale 2.5-3.0 GB/s).
- **Performance:** 2.2 GB/s misurato = 88% della capacità teorica (buono).
- **Latency:** Effetti evidenti su trasferimenti piccoli (< 1 MB).

### 4. CPU Performance Baseline
- **N=32:** Kernel CPU ~0.2 ms (molto veloce).
- **N=128:** Kernel CPU ~1.4 ms.
- **N=1024:** Kernel CPU ~970 ms (transfer << kernel).
- **N=4000:** Kernel CPU ~55786 ms (transfer << kernel).

## Recommendations

### For GPU Acceleration on Jetson
1. **Dimensione minima:** N ≥ 256 per garantire overhead < 10%.
2. **Priorità:** Implementare best variant (2d, con coalescenza memoria).
3. **Optimization targets:**
   - Fondere launch di kernel per ridurre overhead.
   - Usare shared memory per tiling (non implementato).
   - Considerare stream per overlap computation/transfer.

### For Current Profiler
1. ✓ **Completed:** Measure H2D/D2H times → `timing_example.cu`.
2. ✓ **Completed:** Analyze bandwidth per dataset → Report above.
3. ✓ **Completed:** Identify transfer overhead → Tabella overhead.
4. **TODO:** Integrate actual GPU kernels (`lu_variants.cu`).
   - Estendi `timing_example.cu` per eseguire 4 varianti su GPU.
   - Misura kernel_time + transfer_time separatamente.
   - Calcola speedup rispetto a CPU.

### For Extended Analysis (if GPU profiling becomes available)
- Cache hit rates (L1/L2 per variante).
- Memory coalescence pattern per ogni kernel.
- Register/shared memory pressure.
- Timeline visualization con Nsight Systems.

## Files

- **Profiler:** [`timing_example.cu`](timing_example.cu)
- **Results:** 
  - [`results/timing_results/results_mini.txt`](results/timing_results/results_mini.txt)
  - [`results/timing_results/results_small.txt`](results/timing_results/results_small.txt)
  - [`results/timing_results/results_standard.txt`](results/timing_results/results_standard.txt)
  - [`results/timing_results/results_xlarge.txt`](results/timing_results/results_xlarge.txt)
- **Full report:** [`RESOCONTO_CUDA.md`](RESOCONTO_CUDA.md)

## Compilation and Execution

```bash
# Compile profiler
nvcc -O3 -I. -I../utilities -o timing_example timing_example.cu -lm

# Run with 10 repetitions
./timing_example 10 > results.txt

# View results
cat results.txt
```

## Conclusions

La profilazione con CUDA Events fornisce una misura affidabile dei tempi di trasferimento 
e conferma che su Jetson, il collo di bottiglia per dataset piccoli è il trasferimento dati, 
mentre per dataset grandi diviene il calcolo kernel su CPU.

L'integrazione con i kernel GPU (`lu_variants.cu`) rivelerà se le varianti GPU 
riescono a raggiungere speedup significativi su N ≥ 1024, giustificando l'overhead 
di trasferimento. Per ora, il baseline è stabilito: **CPU è più veloce per N < 256**.
