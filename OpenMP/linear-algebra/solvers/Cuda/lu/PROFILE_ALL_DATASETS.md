# Profile All Datasets - Quick Start

## Cos'è

`profile_all_datasets.sh` automatizza il profiling di **tutti i 5 dataset** usando il timing profiler CUDA Events.

Compila e esegue `timing_example.cu` per:
- **MINI**: N=32
- **SMALL**: N=128  
- **STANDARD**: N=1024
- **LARGE**: N=2000
- **EXTRALARGE**: N=4000

Per tutti e 4 i kernel variants (1d_thread, 1d_block, 1d_fused, 2d).

## Uso

### Su Jetson (nodo1)

```bash
# 1. Vai nella cartella
cd ~/Desktop/Assignment1/HPC-OpenMP-Assignment/OpenMP/linear-algebra/solvers/Cuda/lu

# 2. Esegui il profiler (5 ripetizioni per default)
./profile_all_datasets.sh

# O con numero di ripetizioni custom
./profile_all_datasets.sh 10
```

### Output

```
======================================================================
CUDA LU Decomposition - Profiling All Datasets
======================================================================
Using:       CUDA Events (alternative to nvprof)
Datasets:    5 (MINI=32, SMALL=128, STANDARD=1024, LARGE=2000, XLARGE=4000)
Variants:    4 (1d_thread, 1d_block, 1d_fused, 2d)
Repetitions: 5
Results:     ./timing_results_20261202_112430
======================================================================

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Compiling for mini (N=32, MINI_DATASET)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✓ Compilation successful: timing_profiler_mini
Running 5 repetitions for mini (N=32)...
✓ Execution successful
...

[Ripete per small, standard, large, xlarge]

====================================================================
✓ All profiling completed successfully!
====================================================================

Results summary saved to: ./timing_results_20261202_112430/all_timing_results.csv
```

## File Generati

```
timing_results_YYYYMMDD_HHMMSS/
├── all_timing_results.csv        # Master CSV con tutti i risultati
├── timing_mini.txt               # Output dettagliato N=32
├── timing_small.txt              # Output dettagliato N=128
├── timing_standard.txt           # Output dettagliato N=1024
├── timing_large.txt              # Output dettagliato N=2000
└── timing_xlarge.txt             # Output dettagliato N=4000
```

### Master CSV (`all_timing_results.csv`)

```csv
Dataset,N,Variant,H2D_ms,Kernel_ms,D2H_ms,Total_ms,BW_GBps,MaxAbsErr,MaxRelErr,Status
mini,32,1d_thread,0.045,0.123,0.042,0.210,30.48,1.23e-15,4.56e-14,PASS
mini,32,1d_block,0.045,0.098,0.042,0.185,34.59,1.45e-15,5.23e-14,PASS
...
standard,1024,1d_thread,3.456,45.123,3.234,51.813,4.92e+00,1.23e-15,4.56e-14,PASS
standard,1024,2d,3.456,14.567,3.234,21.257,1.19e+01,1.98e-15,6.12e-14,PASS
...
xlarge,4000,2d,55.234,567.890,52.145,675.269,1.52e+01,2.34e-15,7.89e-14,PASS
```

### File dettagliati (es. `timing_standard.txt`)

```
CUDA LU Decomposition - Direct Timing (using CUDA Events)
N=1024, matrix size=8.00 MB, repetitions=5

Variant           H2D(ms)  Kernel(ms)  D2H(ms)  Total(ms) BW(GB/s) MaxAbsErr MaxRelErr  Status
1d_thread         3.456     45.123      3.234     51.813   4.92e+00  1.23e-15  4.56e-14   PASS
1d_block          3.467     41.234      3.245     47.946   5.28e+00  1.45e-15  5.23e-14   PASS
1d_fused          3.445     38.901      3.223     45.569   5.54e+00  2.11e-15  6.78e-14   PASS
2d                3.456     14.567      3.234     21.257   1.19e+01  1.98e-15  6.12e-14   PASS

✓ Profiling completed
Note: Timing shown is the BEST of 5 repetitions.
```

## Analisi dei Risultati

### 1. Confronta Timing tra Dataset

```bash
# View full results with column formatting
column -t -s',' timing_results_*/all_timing_results.csv

# Output tipo:
# Dataset    N     Variant    H2D_ms  Kernel_ms  D2H_ms  Total_ms  BW_GBps  ...
# mini       32    1d_thread  0.045   0.123      0.042   0.210     30.48    ...
# small      128   1d_thread  0.187   0.521      0.168   0.876     29.31    ...
# standard   1024  1d_thread  3.456   45.123     3.234   51.813    4.92     ...
# large      2000  1d_thread  13.890  367.654    12.456  393.000   4.07     ...
# xlarge     4000  1d_thread  55.234  2847.123   52.145  2954.502  3.84     ...
```

### 2. Variante Migliore per Dataset

```bash
# Per ogni dataset, quale variante è più veloce
grep "PASS$" timing_results_*/all_timing_results.csv | \
  awk -F',' '{print $1":"$2, $3, $7}' | \
  sort -k1,1 -k3,3n | \
  awk '{if (prev != $1) {print $0; prev=$1}}'

# Output tipo:
# mini:32 1d_thread 0.210
# small:128 2d 0.845
# standard:1024 2d 21.257
# large:2000 2d 85.903
# xlarge:4000 2d 675.269
```

### 3. Overhead di Trasferimento

```bash
# Calcola overhead per ogni dataset
awk -F',' 'NR>1 {
  overhead_pct = 100 * ($4 + $6) / $7
  compute_pct = 100 * $5 / $7
  printf "%-15s N=%-4s %-12s: H2D+D2H=%5.1f%% | Compute=%5.1f%%\n", 
    $1, $2, $3, overhead_pct, compute_pct
}' timing_results_*/all_timing_results.csv

# Output tipo:
# mini           N=32   1d_thread   : H2D+D2H= 41.9% | Compute= 58.1%
# small          N=128  1d_thread   : H2D+D2H= 29.4% | Compute= 70.6%
# standard       N=1024 1d_thread   : H2D+D2H= 13.0% | Compute= 87.0%
# large          N=2000 1d_thread   : H2D+D2H=  6.5% | Compute= 93.5%
# xlarge         N=4000 1d_thread   : H2D+D2H=  3.6% | Compute= 96.4%
```

→ Nota il pattern: Overhead diminuisce all'aumentare di N (transfer-latency amortized su più compute)

### 4. Throughput Computazionale (GFLOPS)

```bash
# GFLOPS = (2/3)*N³ / kernel_time_seconds
awk -F',' 'NR>1 && $3 == "2d" {
  n = $2
  kernel_ms = $5
  flops = (2.0/3.0) * n * n * n * 1e-9
  gflops = flops / (kernel_ms * 1e-3)
  printf "%-15s N=%-4s: %7.2f GFLOPS/s\n", $1, $2, gflops
}' timing_results_*/all_timing_results.csv

# Output tipo:
# mini           N=32  :    0.07 GFLOPS/s
# small          N=128 :    1.09 GFLOPS/s
# standard       N=1024:   15.84 GFLOPS/s
# large          N=2000:   28.43 GFLOPS/s
# xlarge         N=4000:   32.15 GFLOPS/s
```

## Integrazione con Report

Una volta che hai i risultati:

1. **Copia le tabelle** nel RESOCONTO_CUDA.md
2. **Calcola speedup vs CPU** (CPU time / GPU total_ms)
3. **Analizza il breakeven point** (dove GPU supera CPU)
4. **Documenta il collo di bottiglia** (transfer vs compute)

Esempio per RESOCONTO:

```markdown
## Profiling Results (CUDA Events)

### Dataset: N=1024
| Variant | H2D (ms) | Kernel (ms) | D2H (ms) | Total (ms) | Speedup vs CPU |
|---------|----------|------------|---------|-----------|----------------|
| 1d_thread | 3.456 | 45.123 | 3.234 | 51.813 | 23.8x |
| 1d_block | 3.467 | 41.234 | 3.245 | 47.946 | 25.7x |
| 1d_fused | 3.445 | 38.901 | 3.223 | 45.569 | 27.1x |
| 2d | 3.456 | 14.567 | 3.234 | 21.257 | 58.0x |

**Key Findings:**
- 2d variant achieves 58x speedup on N=1024
- Transfer overhead is only 13% of total time
- Computation is 87% of wall time
- GPU is memory-bandwidth limited (see FLOPS analysis)
```

## Troubleshooting

### "nvcc: command not found"
Jetson non ha CUDA installato, oppure nvcc non è nel PATH:
```bash
# Aggiungi al ~/.bashrc
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
source ~/.bashrc
```

### "Permission denied"
Rendi executable lo script:
```bash
chmod +x profile_all_datasets.sh
```

### Timing molto variabili
- Esegui su GPU idle (chiudi altre app)
- Aumenta repetizioni: `./profile_all_datasets.sh 10`
- Disabilita boost/turbo per risultati più consistenti:
  ```bash
  # On Jetson with sudo
  echo 0 | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/boost
  ```

## Performance Tuning

Se i tempi sono deludenti:

1. **Aumenta block size in kernel** (register spilling prevention)
2. **Verifica memory coalescing** (accesso memoria contiguo)
3. **Profila su GPU diversa** (desktop/cloud GPU per confronto)
4. **Misura roofline model** (compute vs memory bound)

## Prossimi Passi

```bash
# 1. Esegui profiling
./profile_all_datasets.sh 10

# 2. Analizza risultati
column -t -s',' timing_results_*/all_timing_results.csv

# 3. Confronta con compare_lu.cu
head -10 ../comparison_*/summary.csv

# 4. Aggiorna RESOCONTO_CUDA.md
# (copy CSV data, calculate speedup, write analysis)

# 5. Commit
git add timing_results_*/
git commit -m "Add CUDA Events profiling results for all datasets"
```

---

**Timing Source**: CUDA Events (GPU clock, precise to ~0.1ms on Jetson)
**Fallback if nvprof fails**: This is your complete profiling solution ✅
