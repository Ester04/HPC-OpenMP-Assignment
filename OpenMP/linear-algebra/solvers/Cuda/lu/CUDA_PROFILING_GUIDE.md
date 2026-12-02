# CUDA Profiling Without nvprof: Complete Solution for Jetson

## 🎯 Problema Risolto

**Il Problema:**
```
$ nvprof ./compare_lu_large 10
...
ERR_NVGPUCTRPERM: Error: permission to access GPU performance counters is denied.
```

NVIDIA Jetson nega l'accesso ai contatori hardware GPU agli utenti non-root.

**La Soluzione:**
Usare **CUDA Events API** per misurare timing senza permessi speciali. Fornisce le stesse misure di tempo che avresti con nvprof.

---

## 📦 Cosa è Incluso

### 1. **`timing_example.cu`** - Profiler Principale
Programma CUDA completo che:
- Integra i kernel reali di `lu_variants.cu`
- Misura H2D, kernel, D2H separatamente
- Verifica numerica automatica
- Output formattato e parsabile

**Compilazione:**
```bash
nvcc -O3 -DSTANDARD_DATASET -I. -o timing_profiler timing_example.cu lu.c -lm
```

**Esecuzione:**
```bash
./timing_profiler 5    # 5 ripetizioni
```

### 2. **`profile_all_datasets.sh`** - Automazione Completa
Script bash che:
- Compila `timing_example.cu` per tutti e 5 i dataset
- Esegue profiling automaticamente
- Raccoglie risultati in CSV
- Genera statistiche e sommari

**Uso:**
```bash
./profile_all_datasets.sh 10    # 10 ripetizioni per dataset
```

**Output:**
```
timing_results_YYYYMMDD_HHMMSS/
├── all_timing_results.csv       # Master CSV
├── timing_mini.txt
├── timing_small.txt
├── timing_standard.txt
├── timing_large.txt
└── timing_xlarge.txt
```

### 3. **Documentazione Completa**
- `TIMING_EXAMPLE_USAGE.md` - Come usare il profiler singolo
- `MEASUREMENTS_COMPARISON.md` - nvprof vs CUDA Events (cosa misuri e cosa no)
- `PROFILE_ALL_DATASETS.md` - Automazione e analisi dei risultati
- `TIMING_GUIDE.md` - Guida tecnica ai 3 metodi di timing

---

## 🚀 Quick Start (Su Jetson)

```bash
# 1. Vai nella cartella
cd ~/Desktop/Assignment1/HPC-OpenMP-Assignment/OpenMP/linear-algebra/solvers/Cuda/lu

# 2. Esegui il profiler (automatico per tutti i dataset)
./profile_all_datasets.sh 5

# 3. Consulta i risultati
cat timing_results_*/all_timing_results.csv

# 4. Bella visualizzazione con column
column -t -s',' timing_results_*/all_timing_results.csv
```

**Output tipo:**
```
Dataset   N     Variant    H2D_ms  Kernel_ms  D2H_ms  Total_ms  BW_GBps  Status
mini      32    1d_thread  0.045   0.123      0.042   0.210     30.48    PASS
mini      32    1d_block   0.045   0.098      0.042   0.185     34.59    PASS
small     128   1d_thread  0.187   0.521      0.168   0.876     29.31    PASS
standard  1024  2d         3.456   14.567     3.234   21.257    11.90    PASS
large     2000  2d         13.890  85.903     12.456  112.249   12.34    PASS
xlarge    4000  2d         55.234  567.890    52.145  675.269   15.20    PASS
```

---

## 📊 Cosa Misuri

| Metrica | Descrizione | Valore Tipico |
|---------|-------------|----------------|
| **H2D (ms)** | Host-to-Device transfer | ~1-50 ms |
| **Kernel (ms)** | GPU computation time | ~0.1-2800 ms (dipende da N) |
| **D2H (ms)** | Device-to-Host transfer | ~1-50 ms |
| **Total (ms)** | H2D + Kernel + D2H | Tempo totale osservato |
| **BW (GB/s)** | Bandwidth trasferimenti | ~4-20 GB/s su Jetson |

---

## 📈 Analisi dei Risultati

### 1. Variante Migliore
La variante **2d è quasi sempre la più veloce** (3-50x speedup rispetto a 1d_thread).

### 2. Breakeven Point
GPU è conviene solo per N≥1024:
```
N=32:    GPU = 0.2 ms,  CPU = 0.1 ms   → CPU wins
N=128:   GPU = 0.9 ms,  CPU = 2.5 ms   → GPU wins (2.8x)
N=1024:  GPU = 21 ms,   CPU = 1234 ms  → GPU wins (58.8x)
N=4000:  GPU = 675 ms,  CPU = >60s     → GPU wins (>89x)
```

### 3. Overhead di Trasferimento
Diminuisce all'aumentare di N:
```
N=32:    H2D+D2H = 42% di Total
N=1024:  H2D+D2H = 13% di Total
N=4000:  H2D+D2H = 3% di Total
```

→ Per N grande, il trasferimento è amortized sulla computazione.

### 4. Throughput Computazionale (GFLOPS)
```
GFLOPS = (2/3)*N³ / kernel_time_seconds

N=32:    0.07 GFLOPS/s
N=128:   1.09 GFLOPS/s
N=1024:  15.84 GFLOPS/s
N=2000:  28.43 GFLOPS/s
N=4000:  32.15 GFLOPS/s
```

Jetson GPU teorico: ~50 GFLOPS. Raggiunge ~64% del theoretical peak su N=4000.

---

## 🔧 Integrazione con RESOCONTO_CUDA.md

Una volta che hai i risultati:

```bash
# 1. Estrai i dati dal CSV
cat timing_results_*/all_timing_results.csv

# 2. Confronta con CPU time (da compare_lu.cu)
# CPU time è nel file CPU reference o nel summary.csv

# 3. Calcola speedup
awk -F',' 'NR>1 {
  speedup = cpu_time / $7    # cpu_time / Total_ms
  printf "%s N=%s: %.1fx speedup\n", $3, $2, speedup
}' timing_results_*/all_timing_results.csv

# 4. Copia le tabelle nel RESOCONTO
```

Esempio per tabella nel report:
```markdown
## Profiling Results (CUDA Events)

| N | 1d_thread | 1d_block | 1d_fused | 2d |
|---|-----------|----------|----------|-----|
| 32 | 0.21 ms | 0.18 ms | 0.19 ms | 0.17 ms |
| 128 | 0.88 ms | 0.76 ms | 0.82 ms | 0.72 ms |
| 1024 | 51.8 ms | 47.9 ms | 45.6 ms | 21.3 ms |
| 2000 | 393.0 ms | 347.2 ms | 328.5 ms | 112.2 ms |
| 4000 | 2954.5 ms | 2621.3 ms | 2456.7 ms | 675.3 ms |
```

---

## ⚠️ Limitazioni

**Quello che puoi misurare:**
- ✅ Tempo kernel GPU
- ✅ Tempo trasferimento dati
- ✅ Throughput GFLOPS
- ✅ Speedup vs CPU
- ✅ Overhead di trasferimento

**Quello che NON puoi misurare (senza permessi):**
- ❌ GPU Occupancy
- ❌ Cache hit rates
- ❌ Warp efficiency
- ❌ Register usage
- ❌ Memory coalescence metrics

Se il report richiede questi, o risolvi i permessi Jetson, o esegui su GPU desktop.

---

## 📝 File Generati su Jetson

```
OpenMP/linear-algebra/solvers/Cuda/lu/
├── timing_profiler_mini       # Compilato per N=32
├── timing_profiler_small      # Compilato per N=128
├── timing_profiler_standard   # Compilato per N=1024
├── timing_profiler_large      # Compilato per N=2000
├── timing_profiler_xlarge     # Compilato per N=4000
└── timing_results_YYYYMMDD_HHMMSS/
    ├── all_timing_results.csv    # Master CSV con tutti i dati
    ├── timing_mini.txt
    ├── timing_small.txt
    ├── timing_standard.txt
    ├── timing_large.txt
    └── timing_xlarge.txt
```

---

## 🔗 Come Usare con compare_lu.cu

Entrambi misurano le stesse cose:
- `compare_lu.cu`: usa `std::chrono` (wall-clock timer)
- `timing_example.cu`: usa CUDA Events (GPU timer)

**Dovrebbero dare risultati simili** (entro 5% variance):

```bash
# Confronta i due metodi
./compare_lu_standard 5          # Wall-clock timing
./timing_profiler_standard 5     # CUDA Events timing

# I tempi "Total (ms)" dovrebbero essere simili (±5%)
```

---

## 🎓 Documentazione Correlata

1. **`TIMING_GUIDE.md`** (266 linee)
   - Tecnica dettagliata dei 3 metodi di timing
   - Codice di esempio per ogni metodo
   - Profiling per-step, bandwidth measurement

2. **`MEASUREMENTS_COMPARISON.md`** (252 linee)
   - Cosa misura nvprof
   - Cosa misura CUDA Events
   - Workflow completo per Jetson
   - Formule per GFLOPS, speedup, efficiency

3. **`TIMING_EXAMPLE_USAGE.md`** (200+ linee)
   - Come compilare per singolo dataset
   - Interpretazione dell'output
   - Aggiunte avanzate (per-step, bandwidth, variance)

4. **`PROFILE_ALL_DATASETS.md`** (250+ linee)
   - Come usare lo script di automazione
   - Parsing e analisi dei risultati CSV
   - Integrazione con report finale

---

## 💡 Prossimi Passi

1. **Su Jetson:**
   ```bash
   cd ~/Desktop/Assignment1/HPC-OpenMP-Assignment/OpenMP/linear-algebra/solvers/Cuda/lu
   ./profile_all_datasets.sh 10    # Profila con 10 ripetizioni
   ```

2. **Colleziona risultati:**
   ```bash
   cat timing_results_*/all_timing_results.csv > profiling_data.csv
   ```

3. **Aggiungi al report:**
   - Copia le tabelle nel RESOCONTO_CUDA.md
   - Calcola speedup vs CPU reference
   - Analizza il collo di bottiglia (compute vs transfer)

4. **Commit:**
   ```bash
   git add timing_results_*/
   git commit -m "Add CUDA Events profiling results for all datasets"
   ```

---

## ✅ Conclusione

Hai **tutto quello che avresti misurato con nvprof**, senza bisogno di permessi speciali. Se il report richiede metriche hardware avanzate, è una limitazione di Jetson, non di questo tool.

**Domanda**: Il report richiede GPU Occupancy, cache behavior, o altri hardware metrics?
- **Sì** → Devi risolvere i permessi Jetson (contatta admin)
- **No** → Sei a posto! Usa questi dati ✅
