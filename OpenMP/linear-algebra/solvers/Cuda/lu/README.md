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

### Indirizzo della riga pivot calcolato sul device

`lu_variants_device_pivot.cu` mantiene le stesse quattro varianti e gli stessi
argomenti, ma ogni kernel di aggiornamento ricava `pivot_row` da `A`, `n` e `k`
invece di riceverlo come argomento:

```bash
nvcc -O3 -o lu_variants_device_pivot lu_variants_device_pivot.cu
./lu_variants_device_pivot 1024 1d_block 128
```

Entrambe le versioni usano `cudaMalloc` e copie esplicite, non memoria
gestita (UVM). Nell'originale la CPU calcola e passa l'indirizzo device
`A + k * n` senza dereferenziarlo; non serve UVM per passarne il valore.
Nella nuova versione il calcolo dell'indirizzo avviene invece nei thread GPU.
Il risultato numerico, gli accessi alla matrice e il numero di lanci restano
invariati.

Non è scontato che la nuova versione sia più lenta: aggiunge aritmetica sugli
indirizzi nei kernel, ma elimina un parametro e il calcolo corrispondente
sull'host. Il compilatore può ottimizzare tale aritmetica; l'impatto dipende
da GPU, compilatore, dimensione e variante. Per misurarlo, confrontare più
esecuzioni delle due versioni con gli stessi argomenti, dopo un warm-up, usando
sia `gpu_event_ms` sia `host_kernel_ms`. I CUDA event includono anche eventuale
attesa dei lanci dalla CPU, quindi non isolano il solo tempo di esecuzione dei
kernel.

#### Benchmark host vs device sul nodo

Accedere al nodo GPU con la procedura prevista dal proprio ambiente e
posizionarsi nella directory `OpenMP/linear-algebra/solvers/Cuda/lu` della
copia del progetto sul nodo. Se il nodo usa un gestore di code, ottenere
prima un'allocazione GPU secondo le sue regole: gli script non richiedono
automaticamente risorse al gestore.

Servono CUDA con `nvcc`, un compilatore C e Python 3. Per il profiling servono
anche `nvprof` compatibile con la GPU e, se si vuole la telemetria,
`tegrastats`. Usare lo stesso nodo, toolchain e numero di ripetizioni per
entrambe le versioni. Eseguire prima la verifica numerica:

```bash
LU_IMPLEMENTATION=original bash Benchmark/run_comparison.sh results/pivot_host_cpu 3
bash Benchmark/run_comparison_device_pivot.sh results/pivot_device_cpu 3
```

Le directory di output non devono già esistere. I due comandi compilano
rispettivamente `lu_variants.cu` e `lu_variants_device_pivot.cu` per tutti i
dataset, usando le stesse impostazioni, e confrontano l'intera matrice con
la CPU. Controllare che entrambi terminino con successo e che ogni variante
abbia stato `PASS` nei rispettivi `summary.csv`. I tempi CPU/GPU sono nelle
stesse colonne, ma `kernel_speedup_vs_cpu` confronta ciascuna GPU con la CPU,
non direttamente le due versioni GPU.

Per il profiling, se `nvprof` e `tegrastats` sono disponibili:

```bash
LU_IMPLEMENTATION=original USE_SUDO=0 bash Benchmark/cuda_bench.sh results/pivot_host_profile 5
USE_SUDO=0 bash Benchmark/cuda_bench_device_pivot.sh results/pivot_device_profile 5
```

Se `tegrastats` non è disponibile, aggiungere `TELEMETRY=0` a entrambi i
comandi: il profiling resta richiesto, ma i campi di telemetria restano vuoti.
Se `nvprof` non è disponibile o non ha i permessi necessari, lo script di
profiling si interrompe: i confronti numerici sopra non richiedono `nvprof`.
`CUDA_ARCH`, se impostata, deve essere identica per i due run e compatibile
con la GPU e la versione del compilatore.

Confrontare le righe dei due `summary.csv` di profiling con gli stessi
`dataset`, `n`, `variant`, `block_x` e `block_y`, usando per esempio
`host_kernel_ms_median` e `gpu_event_ms_median`; `host_total_ms_median`
include anche le copie. Uno speedup calcolato come
`mediana_host / mediana_device` è maggiore di 1 se il device è più veloce
per quella metrica. Riportare anche variabilità e condizioni del nodo: le
esecuzioni sono separate e una piccola differenza può essere rumore.
I test CPU e quelli NVProf usano processi e misure distinti; non mescolare
direttamente le loro colonne temporali. I benchmark eseguono tutti e cinque i
dataset, incluso `N=4000`: soprattutto il riferimento CPU può richiedere
molto tempo. Per la riproducibilità conservare anche `environment.txt` e i
log generati.

### Stream CUDA e CUDA Graphs

`lu_variants_streams.cu` divide, a ogni passo, l'aggiornamento della riga
`k+1` e quello delle righe successive tra due stream. Gli eventi garantiscono
che entrambi attendano la riga pivot e che il passo successivo attenda entrambi
gli aggiornamenti. Nella variante fusa il primo stream normalizza anche la
nuova riga pivot. La suddivisione aggiunge lanci ed eventi: la concorrenza
effettiva e un eventuale miglioramento non sono garantiti.

`lu_variants_graphs.cu` acquisisce la sequenza di kernel in un CUDA Graph e la
istanza una sola volta. `--repetitions R`, opzionale e posto alla fine degli
argomenti, riutilizza il graph `R` volte, ripristinando ogni volta la stessa
matrice iniziale. Il risultato stampato è quello dell'ultima esecuzione.
Entrambi i programmi continuano a usare `malloc`, `cudaMalloc` e `cudaMemcpy`:
non introducono pinned memory o UVM.

```bash
nvcc -O3 -o lu_variants_streams lu_variants_streams.cu
nvcc -O3 -o lu_variants_graphs lu_variants_graphs.cu
./lu_variants_streams 1024 1d_block 128
./lu_variants_graphs 1024 1d_block 128 --repetitions 10
```

Nel programma con stream, `host_kernel_ms` include anche la creazione e la
distruzione degli stream e degli eventi di sincronizzazione. Nel programma
con graph, `TIMING` riporta la somma dei tempi dei `R` lanci: `host_kernel_ms`
e `gpu_event_ms` escludono costruzione e copie, mentre `host_total_ms`
include costruzione, `R` copie host-to-device e una copia device-to-host.
`GRAPH_SETUP` riporta separatamente il tempo di acquisizione e istanziazione.
Per confrontare i tempi dei kernel dividere per `R`; confrontare i tempi totali
solo con carichi e numero di copie equivalenti.

Nel programma originale, la riga `TIMING,host_kernel_ms,host_total_ms,gpu_event_ms` riporta il tempo
wall-clock dei lanci e della sincronizzazione, il tempo wall-clock delle due
copie e del calcolo, e l'intervallo tra CUDA events nello stream predefinito.
Il totale esclude inizializzazione della matrice, allocazione, creazione degli
eventi e verifica. Gli eventi possono includere tempi di inattività della GPU
mentre la CPU invia i kernel e non equivalgono alla somma dei tempi dei kernel.

Per compilare ed eseguire il confronto con la CPU su tutti i dataset:

```bash
bash Benchmark/run_comparison.sh
```

Per eseguire lo stesso confronto numerico e temporale con la versione stream:

```bash
bash Benchmark/run_comparison_streams.sh results/comparison_streams 3
```

Il confronto usa un warm-up per variante, riparte dagli stessi dati a ogni
ripetizione e confronta l'intera matrice con la CPU. `raw.csv` contiene i
singoli risultati e `summary.csv` le mediane e lo stato `PASS`/`FAIL`. Per gli
stream, il tempo dei kernel misurato dall'host include anche la creazione e la
distruzione degli stream e degli eventi di sincronizzazione.

I dettagli del metodo, della correttezza e le tabelle da compilare sono nel
[resoconto](RESOCONTO_CUDA.md).

Su Jetson con `nvprof` e `tegrastats`, per raccogliere tempi e report:

```bash
bash Benchmark/cuda_bench.sh results/prova 5
```

Per profilare invece la versione con stream, mantenendo gli stessi dataset,
configurazioni e formato dei risultati:

```bash
USE_SUDO=0 bash Benchmark/cuda_bench_streams.sh results/prova_streams 5
```

`environment.txt` identifica l'implementazione utilizzata. Questa misura
non verifica l'intera matrice: usare anche `run_comparison_streams.sh` per la
correttezza. Con kernel concorrenti, `nvprof_kernel_ms` è la somma delle
durate dei kernel rilevate dal profiler e può superare il tempo trascorso;
per l'intervallo complessivo usare `gpu_event_ms` o `host_kernel_ms`.

Lo script prova ogni variante 1D con 128, 256, 512 e 1024 thread per blocco,
e le tile 2D 16x16, 32x8, 32x16, 32x32 e 64x16, su tutti e cinque i dataset.
Le ripetizioni predefinite sono cinque, oppure tre per N >= 2000.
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
