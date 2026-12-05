# LU senza pivoting in CUDA

`lu.c` contiene il riferimento sequenziale PolyBench. Per studiare le quattro
mappature CUDA in modo diretto, usare `lu_variants.cu`; il precedente
`lu_cuda_A.cu` rimane disponibile con il suo harness di confronto. La matrice
è memorizzata in row-major e si assume che i pivot siano non nulli (non viene
eseguito pivoting).

La matrice di `lu.c`, definita da `A[i][j] = (i+1)(j+1)/N`, ha rango 1 e
produce pivot nulli per `N > 1`. Per questo motivo il programma CUDA usa una
matrice diagonale dominante: consente di confrontare le mappature senza
introdurre il pivoting, ma non riproduce i valori della matrice PolyBench.

## Varianti

| Variante | Mappatura | Accessi globali |
| --- | --- | --- |
| `1d_thread` | Un thread per riga aggiornata; il thread scorre le colonne. | Tra thread dello stesso warp le righe sono distanti `N` elementi: accessi non coalescenti. È il caso negativo di confronto. |
| `1d_block` | Un blocco per riga; i thread del blocco coprono le colonne. | Thread adiacenti accedono a colonne adiacenti: accessi coalescenti. |
| `1d_fused` | Come `1d_block`; il blocco che aggiorna la riga `k+1` la normalizza al termine dell'aggiornamento. | Mantiene accessi coalescenti e combina aggiornamento e normalizzazione in un lancio. |
| `2d` | Griglia e blocchi 2D; un thread per elemento `(i,j)`. | `threadIdx.x` percorre le colonne, così i thread adiacenti accedono a elementi contigui. |

## Confronto teorico

In ogni passo `k`, il fattore `A[i][k]` è comune a tutta la riga `i`, mentre
`A[k][j]` è comune alle righe aggiornate. Le quattro varianti eseguono lo
stesso lavoro aritmetico, di ordine `O(N^3)` (circa `2/3 N^3` FLOP); cambia
come quel lavoro è distribuito e quanto efficientemente sono trasferiti i dati.

`1d_thread` assegna poco lavoro a ciascun thread ma, per una stessa colonna
`j`, il warp visita indirizzi separati da `N * sizeof(double)`. Questo può
richiedere molte transazioni di memoria. `1d_block` assegna una riga a un
blocco: gli accessi a `A[i][j]` e `A[k][j]` sono contigui tra thread vicini,
ma il parallelismo disponibile diminuisce quando restano poche righe o poche
colonne. `2d` espone parallelismo per elemento e conserva la contiguità lungo
`j`; richiede però una scelta della forma del blocco e gestisce i bordi con
maschere.

Le varianti non fuse lanciano due kernel per passo (`2(N-1)` lanci): uno per
normalizzare la riga pivot e uno per aggiornare la sottomatrice. `1d_fused`
normalizza inizialmente la riga zero e poi usa un kernel per passo (`N`
lanci). La sincronizzazione interna al blocco è sufficiente perché solo il
blocco della riga `k+1` deve attendere che il proprio aggiornamento termini
prima di normalizzarla; il confine tra kernel ordina i passi successivi.
Questo riduce l'overhead di lancio, ma non elimina la dipendenza sequenziale
tra i diversi valori di `k`.

## Compilazione e selezione

Con una toolchain CUDA installata:

```bash
nvcc -O3 -o lu_variants lu_variants.cu
./lu_variants 1024 1d_block
```

Il programma accetta `N` e una variante (`1d_thread`, `1d_block`, `1d_fused`
o `2d`). Il default è `N=512` e `1d_block`. Per le varianti 1D un terzo
argomento opzionale imposta il numero di thread per blocco, sia per
l'aggiornamento sia per la normalizzazione; il default è 512. Per `2d` si
possono invece specificare entrambe le dimensioni della tile di aggiornamento;
la normalizzazione usa 512 thread. Le dimensioni sono verificate rispetto ai
limiti del dispositivo.

```bash
./lu_variants 1024 1d_block 128
./lu_variants 1024 1d_fused 1024
./lu_variants 1024 2d 32 8
```

La riga `TIMING,host_kernel_ms,host_total_ms,gpu_event_ms` riporta il tempo
wall-clock dei lanci e della sincronizzazione, il tempo wall-clock delle due
copie e del calcolo, e l'intervallo tra CUDA events nello stream predefinito.
Il totale esclude inizializzazione della matrice, allocazione, creazione degli
eventi e verifica. Gli eventi possono includere tempi di inattività della GPU
mentre la CPU invia i kernel e non equivalgono alla somma dei tempi dei kernel.

Per compilare ed eseguire il confronto con la CPU su tutti i dataset:

```bash
bash Benchmark/run_comparison.sh
```

I dettagli del metodo, della correttezza e le tabelle da compilare sono nel
[resoconto](RESOCONTO_CUDA.md).

Su Jetson con `nvprof` e `tegrastats`, per raccogliere tempi e report:

```bash
bash Benchmark/cuda_bench.sh results/prova 5
```

Lo script prova ogni variante 1D con 128, 256, 512 e 1024 thread per blocco,
su tutti e cinque i dataset. Le ripetizioni predefinite sono cinque, oppure
tre per N >= 2000. Il ciclo delle tile 2D rimane disabilitato nello script.
Per ogni ripetizione vengono eseguiti **due processi distinti**: uno senza
profiler, per i tempi e la telemetria, e uno con `nvprof`, per le attività GPU.
In questo modo il profiler non altera le misure host e CUDA events riportate
in `timings.csv`. I tempi non sono direttamente sincronizzati tra i due run.

`results.csv` contiene le attività NVProf; `timings.csv` contiene i tempi e le
mediane dei campioni `tegrastats` per singola esecuzione; `summary.csv` riporta
per configurazione il numero di campioni validi, mediana, deviazione assoluta
mediana (MAD), minimo e massimo di ogni metrica. Per la telemetria le statistiche
aggregano le mediane delle singole esecuzioni. Le misure mancanti restano vuote,
non zero; i log grezzi restano disponibili per controllare i dati.

Il campionamento copre l'intero processo non profilato, inclusi avvio e
inizializzazione, non solo il calcolo; per run brevi può non esserci alcun
campione durante i kernel. La frequenza è `GR3D_FREQ` in MHz, la temperatura
è il sensore `GPU`, e la potenza è la lettura corrente in mW di
`POM_5V_GPU` o `VDD_GPU`, se presente: il nome del rail viene conservato.
Un rail condiviso CPU/GPU non viene presentato come potenza della sola GPU.
Intervallo predefinito: 100 ms, modificabile con `TELEMETRY_INTERVAL_MS`.
Se `tegrastats` non è disponibile lo script si ferma; usare esplicitamente
`TELEMETRY=0` per eseguire senza telemetria. Per disattivare l'uso predefinito
di sudo con `nvprof`, impostare `USE_SUDO=0`. Il monitor può non esporre tutti
i sensori su ogni Jetson; in tal caso lo script avvisa e lascia i campi vuoti.
I report non sostituiscono il confronto numerico di `run_comparison.sh`.

## Possibili sviluppi

Come passi successivi si possono valutare una variante tiled che riusa tile
della matrice in shared memory, l'uso del reciproco del pivot per la
normalizzazione e una versione con pivoting parziale. Sono confronti separati:
il tiling cambia il riuso dei dati, il reciproco può cambiare l'aritmetica
floating-point e il pivoting modifica dipendenze e scambi di righe.
