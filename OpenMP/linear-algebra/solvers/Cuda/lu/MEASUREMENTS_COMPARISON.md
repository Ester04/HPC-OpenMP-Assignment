# Confronto Misure: nvprof vs timing_example.cu

## Il Problema

Su NVIDIA Jetson, `nvprof` fallisce con **ERR_NVGPUCTRPERM**: i contatori GPU hardware non sono accessibili a utenti non-root.

```
$ nvprof ./compare_lu_large 10
...
ERR_NVGPUCTRPERM: Error: permission to access GPU performance counters is denied.
```

**Tuttavia**, puoi comunque misurare ESATTAMENTE le stesse cose che avresti misurato con nvprof usando **CUDA Events**!

---

## Cosa Misura nvprof (Normalmente)

nvprof fornisce **due categorie di metriche**:

### 1️⃣ **GPU Timing** (DISPONIBILE)
```
GPU Activity            Duration (ms)
-----------------------------------
kernel_normalize        3.456 ms
update_one_thread       45.123 ms
kernel_update           41.234 ms
...
H2D Transfer            3.456 ms
D2H Transfer            3.234 ms
```

**→ Questa parte funziona con `timing_example.cu`**

### 2️⃣ **Hardware Metrics** (NON DISPONIBILE su Jetson)
```
Kernel: 1d_thread
  Registers per thread       : 64
  Shared Memory per block    : 1024 bytes
  GPU Occupancy              : 42.5%
  L1 Cache Hit Rate          : 65.3%
  L2 Cache Hit Rate          : 78.9%
  Branch Efficiency          : 91.2%
  Warp Efficiency            : 87.5%
  ...
```

**→ Questa parte RICHIEDE permessi hardware su Jetson (non disponibile)**

---

## Cosa Puoi Fare con `timing_example.cu`

Sostituisci **completamente** la categoria 1️⃣:

| Metrica | nvprof | timing_example.cu | Note |
|---------|--------|-------------------|-------|
| Kernel execution time | ✅ | ✅ | CUDA Events precisi |
| H2D transfer time | ✅ | ✅ | Misurato separatamente |
| D2H transfer time | ✅ | ✅ | Misurato separatamente |
| Total elapsed | ✅ | ✅ | H2D + kernel + D2H |
| Bandwidth G2G | ✅ | ✅ | Calcolato da trasferimenti |
| Throughput GFLOPS | ⚠️ | ✅ | Calcolabile dai tempi |
| **GPU Occupancy** | ⚠️ | ❌ | Richiede permessi hardware |
| **Cache Hit Rates** | ⚠️ | ❌ | Richiede contatori hardware |
| **Memory Coalescence** | ⚠️ | ❌ | Richiede contatori hardware |

---

## Come Compilare e Usare

### Compilazione

```bash
# Single run:
nvcc -O3 -DN=1024 -I. -o timing_profiler timing_example.cu lu.c -lm

# Oppure nel Makefile ci sono già i target:
make timing_profiler_large
make timing_profiler_xlarge
```

### Esecuzione

```bash
# 10 ripetizioni per misure statistiche
./timing_profiler 10

# Output tipo:
# ========================================
# CUDA LU Decomposition - Direct Timing
# N=1024, matrix size=8.00 MB, repetitions=10
#
# Variant           H2D(ms)  Kernel(ms)  D2H(ms)  Total(ms) BW(GB/s) MaxAbsErr MaxRelErr  Status
# 1d_thread         3.456     45.123      3.234     51.813   4.92e+00  1.23e-15  4.56e-14   PASS
# 1d_block          3.467     41.234      3.245     47.946   5.28e+00  1.45e-15  5.23e-14   PASS
# 1d_fused          3.445     38.901      3.223     45.569   5.54e+00  2.11e-15  6.78e-14   PASS
# 2d                3.456     14.567      3.234     21.257   1.19e+01  1.98e-15  6.12e-14   PASS
# ========================================
```

---

## Interpretazione dei Risultati

### Timing Breakdown

```
Total = H2D (Transfer) + Kernel (GPU Work) + D2H (Transfer)
  51.8 = 3.5 (upload) + 45.1 (compute) + 3.2 (download)
```

**Cosa significa:**
- Se **Kernel >> H2D + D2H**: Il collo di bottiglia è la computazione GPU
- Se **H2D + D2H >> Kernel**: Il collo di bottiglia è il trasferimento dati (PCIe)

### Bandwidth

```
BW = (2 × Bytes) / (H2D + D2H)
   = (2 × 8.0e6 B) / (6.7e-3 s)
   = 2.39 GB/s
```

Confronta con la specifica hardware di Jetson (tipicamente 25-50 GB/s).

### Varianza

L'output mostra il **miglior tempo** (best of N repetitions). Vuoi media/std?

```bash
# Modifica timing_example.cu per salvare tutti i tempi:
Kernel time [rep 1]: 45.123 ms
Kernel time [rep 2]: 45.145 ms
Kernel time [rep 3]: 45.098 ms
...
Kernel time [avg]:   45.121 ± 0.018 ms
```

---

## Metriche Aggiuntive (Calcolabili)

Una volta che hai i tempi, puoi calcolare:

### 1. Throughput GFLOPS

```python
# LU decomposition ha ~2/3 * N³ operazioni floating-point
flops = (2.0/3.0) * N**3
gflops = flops / (kernel_ms_1e-3) / 1e9
print(f"Throughput: {gflops:.2f} GFLOPS/s")

# Esempio per N=1024:
# flops = 715 × 10^9
# kernel_ms = 45.123 ms = 0.045123 s
# gflops = 715e9 / 0.045123 / 1e9 = 15.8 GFLOPS/s
```

### 2. Speedup vs CPU

```python
cpu_time_ms = 1234.5  # Misurato dal CPU reference
gpu_time_ms = 51.8    # Total (H2D + kernel + D2H)
speedup = cpu_time_ms / gpu_time_ms
print(f"Speedup: {speedup:.2f}x")
```

### 3. Efficienza di Trasferimento

```python
h2d_bw = bytes / (h2d_ms * 1e-3) / 1e9
d2h_bw = bytes / (d2h_ms * 1e-3) / 1e9
print(f"H2D Bandwidth: {h2d_bw:.2f} GB/s")
print(f"D2H Bandwidth: {d2h_bw:.2f} GB/s")
```

### 4. Time Breakdown Percentuale

```python
h2d_pct = 100 * h2d_ms / total_ms
kernel_pct = 100 * kernel_ms / total_ms
d2h_pct = 100 * d2h_ms / total_ms

print(f"Overhead (H2D + D2H): {h2d_pct + d2h_pct:.1f}%")
print(f"Computation:          {kernel_pct:.1f}%")
```

---

## Workflow Completo su Jetson

```bash
# 1. Compila il profiler
nvcc -O3 -DN=1024 -I. -o timing_profiler timing_example.cu lu.c -lm

# 2. Esegui per tutti i dataset
for N in 32 128 256 1024 2048; do
    nvcc -O3 -DN=$N -I. -o timing_prof_$N timing_example.cu lu.c -lm
    ./timing_prof_$N 5 > results_$N.txt
done

# 3. Raccogli e analizza i risultati
# → Tabelle di timing per ogni variante e dataset
# → Calcola speedup vs CPU
# → Identifica breakeven point
# → Analizza overhead di trasferimento
```

---

## Cosa NON Puoi Fare (senza permessi hardware)

Se il report richiede:
- ❌ **GPU Occupancy**: "Quanto è occupato il GPU?"
- ❌ **Cache behavior**: "Qual è l'hit rate L1/L2?"
- ❌ **Memory coalescing**: "Sono coalescent gli accessi?"
- ❌ **Register pressure**: "Quanti registri per thread?"
- ❌ **Warp efficiency**: "Efficienzza dei warp?"

**Allora devi:**
1. Chiedere accesso root a Jetson, oppure
2. Eseguire su GPU con permessi normali (desktop/cloud GPU), oppure
3. Fare un'analisi teorica dal codice (non empirica)

---

## Confronto Finale

| Aspetto | nvprof | timing_example.cu | winner |
|---------|--------|-------------------|--------|
| **Facilità di setup** | ✅ (1 comando) | ✅ (1 compilazione) | Tie |
| **Timing accuracy** | ✅ | ✅ | Tie |
| **Funziona su Jetson** | ❌ (ERR_NVGPUCTRPERM) | ✅ | timing |
| **Hardware metrics** | ✅ | ❌ | nvprof |
| **Customizzabilità** | ❌ (black box) | ✅ (source code) | timing |
| **Per-step profiling** | ⚠️ (verbose output) | ✅ (facile aggiungere) | timing |
| **Output parsabile** | ⚠️ (testo misto) | ✅ (tabella CSV-like) | timing |

**Verdict**: Su Jetson con ERR_NVGPUCTRPERM, `timing_example.cu` è la **soluzione migliore** per misure di tempo. Se servono metriche hardware, è necessario risolvere i problemi di permesso a livello di sistema.

---

## Prossimi Passi

1. **Compila e testa** `timing_example.cu` su Jetson
2. **Confronta i risultati** con `compare_lu.cu` (dovrebbero essere simili)
3. **Aggiungi per-step profiling** se serve granularità maggiore
4. **Usa per il report finale** al posto dei dati nvprof

Ora puoi scrivere il report di performance anche senza nvprof! ✅
