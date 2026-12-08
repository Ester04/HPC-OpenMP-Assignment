# Decomposizione LU: ottimizzazioni e risultati CUDA

## 1. Obiettivo e dati disponibili

Si confrontano il riferimento CPU sequenziale di [lu.c](lu.c), le quattro
mappature GPU di [lu_variants.cu](lu_variants.cu) e la loro versione con due
stream di [lu_variants_streams.cu](lu_variants_streams.cu). La
decomposizione usa numeri `double`, una matrice memorizzata per righe e non
esegue pivoting.

Il resoconto distingue tre esperimenti:

| Esperimento | Nodo e data | Dati utilizzati |
| --- | --- | --- |
| CPU vs varianti GPU base | `nano1`, 1 dicembre 2026 | [Mediane](<results/versioni base/comparison_20261201_232330/summary.csv>), [campioni](<results/versioni base/comparison_20261201_232330/raw.csv>), [ambiente](<results/versioni base/comparison_20261201_232330/environment.txt>) |
| CPU vs varianti GPU con stream | `nano4`, 8 dicembre 2026 | [Mediane](results/streams/comparison_streams_20261208_154425/summary.csv), [campioni](results/streams/comparison_streams_20261208_154425/raw.csv), [ambiente](results/streams/comparison_streams_20261208_154425/environment.txt) |
| Profiling delle varianti base e tile 2D | `nano1`, 4 dicembre 2026 | [Dati NVProf](<results/versioni base/CudaBenchmark_26-12-03/results.csv>), [analisi delle singole ripetizioni](<results/versioni base/CudaBenchmark_26-12-03/ANALISI_BENCHMARK.md>), [ambiente](<results/versioni base/CudaBenchmark_26-12-03/environment.txt>) |

I confronti base e stream sono stati eseguiti su **nodi e in giornate
diverse**: i loro risultati sono utili per un confronto orientativo, ma non
isolano l'effetto degli stream da differenze di ambiente o carico. Entrambi
registrano Linux aarch64, CUDA/nvcc 10.2.300 e compilatore C 7.5.0.
`nvidia-smi` non era disponibile: i file di ambiente non identificano
completamente modello e caratteristiche della GPU di ogni nodo.

## 2. Teoria e ottimizzazioni

### Algoritmo e dipendenze

Per una matrice `A`, ogni passo `k` normalizza gli elementi della riga pivot
a destra della diagonale, poi aggiorna la sottomatrice:

```text
A[k][j] = A[k][j] / A[k][k]                  per j > k
A[i][j] = A[i][j] - A[i][k] * A[k][j]       per i,j > k
```

Il lavoro complessivo è `O(N^3)`, con circa `2/3 N^3` operazioni aritmetiche.
Le celle della sottomatrice possono essere aggiornate in parallelo dopo la
normalizzazione della riga pivot; i passi successivi dipendono però dai
risultati precedenti. Il parallelismo disponibile diminuisce verso la fine.

Il risultato è scritto in `A`: la parte inferiore, diagonale inclusa,
rappresenta `L`; la parte superiore rappresenta `U`, con diagonale unitaria
implicita. Senza pivoting, l'algoritmo richiede pivot non nulli e non è
necessariamente stabile per matrici generiche.

### Mappature e fusione dei kernel

| Variante | Idea | Effetto atteso e limite |
| --- | --- | --- |
| `1d_thread` | Un thread aggiorna un'intera riga, scorrendo le colonne. | Tra thread vicini gli accessi alla matrice aggiornata sono distanti `N` elementi; è il caso di riferimento non coalescente. |
| `1d_block` | Un blocco aggiorna una riga e distribuisce le colonne tra i thread. | Thread adiacenti accedono a colonne adiacenti, favorendo la coalescenza; il numero di blocchi si riduce nei passi finali. |
| `1d_fused` | Come `1d_block`, ma il blocco che aggiorna la riga `k+1` la normalizza subito dopo. | Riduce i lanci, ma aggiunge una barriera nel blocco e non elimina la dipendenza fra passi. |
| `2d` | Un thread aggiorna un elemento; la dimensione `x` attraversa le colonne. | Espone parallelismo su righe e colonne, con accessi contigui lungo `x`; forma del blocco e bordi influenzano l'efficienza. |

Nella variante fusa una `__syncthreads()` attende il completamento
dell'aggiornamento della riga `k+1` prima della sua normalizzazione. Per
`N >= 2`, le varianti non fuse eseguono `2(N-1)` lanci: uno di
normalizzazione e uno di aggiornamento per passo. La fusa esegue `N` lanci:
normalizza inizialmente la riga 0 e usa un kernel fuso per ciascuno dei
`N-1` passi. Meno lanci non garantiscono da soli un tempo inferiore.

### Due stream

La versione stream divide ogni aggiornamento tra `pivot_stream`, che
aggiorna la riga `k+1`, e `rest_stream`, che aggiorna le righe successive.
La riga pivot viene preparata prima delle letture. Gli eventi `pivot_ready`
e `rest_done`, insieme all'ordine delle operazioni in ciascuno stream,
garantiscono le dipendenze; prima del passo successivo questa
implementazione attende il completamento di entrambe le parti.

Nella variante fusa il primo stream aggiorna e normalizza la futura riga
pivot, mentre l'altro aggiorna le righe restanti. I due lavori possono
sovrapporsi perché scrivono righe diverse; la sovrapposizione effettiva non
è garantita. La divisione comporta anche ulteriori lanci e sincronizzazioni,
oltre alla gestione di stream ed eventi.

## 3. Metodo sperimentale

### Confronti con la CPU

I due confronti usano i dataset di [lu.h](lu.h): MINI `N=32`, SMALL `128`,
STANDARD `1024`, LARGE `2000` ed EXTRALARGE `4000`. Per ogni dataset sono
registrate tre ripetizioni per CPU e per ciascuna delle quattro varianti GPU.
Il programma di confronto effettua un warm-up non misurato e ripristina gli
stessi dati iniziali prima di ogni ripetizione.

La matrice di prova ha diagonale `N` ed elementi fuori diagonale
`((i + 2*j) % 16) / 16`. Si usa il kernel CPU effettivo di `lu.c`, ma non
la sua inizializzazione originale, che produce una matrice di rango 1 e non
è adatta a questa LU senza pivoting.

Ogni matrice GPU viene confrontata elemento per elemento con l'ultimo
risultato CPU, usando la condizione
`|GPU-CPU| <= 1e-10 + 1e-9 * |CPU|`; NaN e infiniti causano fallimento. È
una verifica su questa famiglia di matrici, non una prova per qualsiasi
input né una verifica indipendente del residuo `A-LU`.

- **Kernel**: tempo wall-clock host dei lanci e della sincronizzazione GPU;
  non è il tempo dei soli kernel sulla GPU. Per gli stream include anche
  creazione e distruzione di stream ed eventi.
- **Totale**: tempo wall-clock che include anche una copia host-to-device e
  una device-to-host; esclude inizializzazione, allocazione e verifica.
- **Speedup CPU/GPU**: mediana del kernel CPU divisa per la mediana del
  tempo kernel GPU. Un valore maggiore di 1 favorisce la GPU; non include
  le copie.

Per il confronto stream, il file di ambiente annota `32x8` come blocco 2D
predefinito per LARGE. Il file di ambiente base non registra le dimensioni
di blocco: in particolare, non si può dimostrare dai metadati che il blocco
2D del confronto base sia identico a quello stream. I rapporti fra le due
colonne 2D vanno quindi letti con ulteriore cautela.

### Profiling delle varianti base

L'esperimento NVProf usa processi separati e riporta attività GPU profilate,
non i tempi wall-clock della tabella precedente. Per ciascuna configurazione
erano previste cinque ripetizioni. I tempi della tabella 2D sono le mediane
della somma dei tempi dei kernel di normalizzazione e aggiornamento,
escluse le copie.

Sono disponibili **189 profili validi su 200 attesi**: per `N=4000` la tile
`32x16` ha quattro ripetizioni valide, mentre `32x32` e `64x16` non hanno
profili disponibili. Le 1D del profiling storico non registrano una sweep
di dimensioni di blocco; non si possono ricavare da questi dati confronti
tra 128, 256, 512 e 1024 thread.

## 4. Correttezza e tempi misurati

### Esito numerico

| N | Base: varianti GPU | Stream: varianti GPU | Massimo errore assoluto registrato |
| ---: | --- | --- | ---: |
| 32 | 4/4 PASS | 4/4 PASS | 0 |
| 128 | 4/4 PASS | 4/4 PASS | 0 |
| 1024 | 4/4 PASS | 4/4 PASS | 0 |
| 2000 | 4/4 PASS | 4/4 PASS | 0 |
| 4000 | 4/4 PASS | 4/4 PASS | 0 |

In ciascun esperimento le 20 combinazioni GPU hanno tre campioni `PASS`:
60 verifiche per la base e 60 per gli stream. Gli errori massimi assoluti e
relativi registrati nei rispettivi CSV sono zero per questi input.

### Mediane CPU

| N | CPU nel confronto base (ms) | CPU nel confronto stream (ms) |
| ---: | ---: | ---: |
| 32 | 0.027292 | 0.027917 |
| 128 | 1.434139 | 1.451489 |
| 1024 | 998.030 | 976.871 |
| 2000 | 6910.408 | 6972.950 |
| 4000 | 59372.826 | 60197.171 |

### Mediane GPU e confronto indicativo

Tempi in millisecondi, arrotondati a tre decimali. Gli speedup usano la CPU
misurata nello **stesso** esperimento della rispettiva GPU. L'ultima colonna
è `kernel stream / kernel base`: sopra 1 significa che la mediana stream è
maggiore, sotto 1 che è minore. È un rapporto tra esperimenti separati, non
uno speedup controllato degli stream.

| N | Variante | Base kernel | Base totale | Stream kernel | Stream totale | CPU/base | CPU/stream | Stream/base |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | `1d_thread` | 1.476 | 1.600 | 2.432 | 2.546 | 0.02 | 0.01 | 1.65 |
| 32 | `1d_block` | 1.485 | 1.574 | 2.415 | 2.501 | 0.02 | 0.01 | 1.63 |
| 32 | `1d_fused` | 0.758 | 0.844 | 1.681 | 1.766 | 0.04 | 0.02 | 2.22 |
| 32 | `2d` | 1.442 | 1.527 | 2.402 | 2.501 | 0.02 | 0.01 | 1.67 |
| 128 | `1d_thread` | 5.817 | 6.133 | 9.895 | 10.134 | 0.25 | 0.15 | 1.70 |
| 128 | `1d_block` | 5.623 | 5.855 | 9.822 | 10.055 | 0.26 | 0.15 | 1.75 |
| 128 | `1d_fused` | 2.890 | 3.060 | 6.748 | 6.929 | 0.50 | 0.22 | 2.34 |
| 128 | `2d` | 5.724 | 5.892 | 9.671 | 9.872 | 0.25 | 0.15 | 1.69 |
| 1024 | `1d_thread` | 1219.526 | 1226.932 | 1249.271 | 1257.178 | 0.82 | 0.78 | 1.02 |
| 1024 | `1d_block` | 341.234 | 348.772 | 376.393 | 383.867 | 2.92 | 2.60 | 1.10 |
| 1024 | `1d_fused` | 351.179 | 358.711 | 367.221 | 375.150 | 2.84 | 2.66 | 1.05 |
| 1024 | `2d` | 326.591 | 334.336 | 357.370 | 365.133 | 3.06 | 2.73 | 1.09 |
| 2000 | `1d_thread` | 26715.242 | 26748.752 | 27897.067 | 27932.856 | 0.26 | 0.25 | 1.04 |
| 2000 | `1d_block` | 2625.830 | 2653.086 | 2785.638 | 2817.323 | 2.63 | 2.50 | 1.06 |
| 2000 | `1d_fused` | 2632.403 | 2659.628 | 2765.815 | 2794.879 | 2.63 | 2.52 | 1.05 |
| 2000 | `2d` | 2479.793 | 2506.967 | 2747.808 | 2777.355 | 2.79 | 2.54 | 1.11 |
| 4000 | `1d_thread` | 431546.067 | 431673.737 | 400017.874 | 400126.988 | 0.14 | 0.15 | 0.93 |
| 4000 | `1d_block` | 22674.025 | 22781.671 | 22821.365 | 22929.983 | 2.62 | 2.64 | 1.01 |
| 4000 | `1d_fused` | 22666.219 | 22775.338 | 22715.266 | 22824.223 | 2.62 | 2.65 | 1.00 |
| 4000 | `2d` | 20191.353 | 20299.013 | 22282.357 | 22392.293 | 2.94 | 2.70 | 1.10 |

Le colonne totale e kernel sono mediane calcolate separatamente: la loro
differenza è indicativa, non necessariamente la mediana del costo delle
copie sulle stesse ripetizioni.

## 5. Profiling: scelta della tile 2D

Mediana della somma delle attività GPU dei kernel, in ms, dalle esecuzioni
NVProf delle **varianti base**. Sono misure profilate, da non confrontare
direttamente come se fossero il tempo wall-clock della tabella precedente.
Ogni cella contiene cinque campioni, salvo dove specificato.

| N | 16x16 | 32x8 | 32x16 | 32x32 | 64x16 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | **0.093312** | 0.093524 | 0.095293 | 0.099513 | 0.101647 |
| 128 | **0.873409** | 0.885630 | 0.926118 | 1.068463 | 1.086234 |
| 1024 | 361.739 | **339.939** | 396.132 | 464.971 | 438.417 |
| 2000 | 2790.249 | **2592.482** | 3077.155 | 3551.214 | 3359.569 |
| 4000 | 22917.728 | **21273.415** | 25296.514 (4) | — | — |

Il grassetto indica il minimo **tra i dati disponibili** per ogni riga. A
`N=4000` la sweep è incompleta, quindi non si può escludere che una delle
configurazioni mancanti sia più veloce.

Per il tentativo di profiling degli stream è disponibile un solo tempo non
profilato, relativo a `N=32`, `1d_thread`, 128 thread: `host_kernel_ms`
2.471044, `host_total_ms` 2.629120 e `gpu_event_ms` 2.262028. Il
[report NVProf](results/streams/cuda_bench_streams_20261208_154421/MINI_32_1d_thread_128xNA_r1.nvprof.csv)
riporta `ERR_NVGPUCTRPERM` e nessun kernel profilato; non esiste una sweep
stream completa da confrontare. Questa limitazione riguarda quel tentativo:
il profiling base sopra contiene invece attività GPU valide ed è stato
eseguito con permessi diversi. Il warning sul profiling della Unified Memory
nei report base non implica, da solo, l'assenza di attività GPU.

## 6. Interpretazione dei risultati

### Dimensione della matrice e mappatura

- Per `N=32` e `N=128` la CPU è più veloce di tutte le varianti GPU in
  entrambi i confronti. In base, la fusa è la migliore GPU: a `N=128` misura
  2.890 ms contro 5.623 ms di `1d_block`. La riduzione dei lanci è una
  spiegazione plausibile, non una misura isolata del loro costo.
- Tra le dimensioni testate, a partire da `N=1024` le varianti base
  `1d_block`, `1d_fused` e `2d` superano la CPU nel tempo kernel; questo non
  identifica la soglia esatta di pareggio per tutte le dimensioni intermedie.
  La `2d` base raggiunge circa 3.06x, 2.79x e 2.94x rispettivamente a
  `N=1024`, `2000` e `4000`.
- `1d_thread` degrada nettamente per matrici grandi: a `N=4000` impiega
  circa 431546 ms contro 20191 ms della `2d` base, circa 21 volte tanto.
  L'accesso a righe distanti tra thread vicini è coerente con questo
  risultato, ma i tempi non misurano direttamente le transazioni di memoria.
- Per `N=1024` la fusa base è leggermente più lenta di `1d_block`
  (351.179 contro 341.234 ms); a `N=4000` le mediane sono molto vicine.
  Il beneficio dei lanci eliminati può diventare piccolo rispetto al lavoro
  di aggiornamento e ai costi aggiuntivi della fusione.
- La differenza fra mediane kernel e totale cresce in valore assoluto per
  matrici grandi, ma è piccola rispetto al calcolo: per `2d` base a
  `N=4000` è circa 108 ms su 20299 ms totali. Le misure non permettono di
  attribuire con precisione tutta la differenza alle sole copie.

### Tile e stream

Nel profiling base, `16x16` è la migliore fra le tile misurate per `N=32`
e `128`, mentre `32x8` è la migliore disponibile da `N=1024`. Le tile più
grandi non risultano automaticamente migliori: occupazione, bordi e
distribuzione del lavoro sono possibili fattori, ma non sono stati misurati
con contatori in questi report.

Le mediane stream sono maggiori di quelle base per tutte le varianti a
`N=32`, `128`, `1024` e `2000`. A `N=4000`, `1d_thread` ha invece una
mediana stream inferiore, `1d_block` e `1d_fused` sono vicine e `2d` è più
lenta nei dati stream. Per le dimensioni piccole, la gestione dei due
stream, degli eventi e dei lanci aggiuntivi è una possibile spiegazione del
peggioramento. Tuttavia i run sono su nodi diversi, con soli tre campioni e
senza timeline di concorrenza: **non si può attribuire con certezza ogni
differenza agli stream**, né dimostrare che i kernel si siano sovrapposti.
Per la `2d` resta anche l'incertezza sulla configurazione base registrata.

## 7. Limiti e prossimi passi

1. Ripetere base e stream sullo stesso nodo, con identici blocchi, stesso
   compilatore e input; alternare l'ordine e raccogliere più campioni,
   riportando anche la dispersione.
2. Completare la sweep 2D a `N=4000` e acquisire una sweep 1D con dimensioni
   di blocco diverse. I risultati della prova `CudaBenchmark_1d_differentSize`
   non sono presenti tra i file disponibili per questo resoconto.
3. Raccogliere, se il nodo lo consente, una timeline e metriche di memoria,
   occupazione e attività GPU: servono per verificare le ipotesi su
   coalescenza, overhead e sovrapposizione degli stream.
4. Valutare il riuso dei dati con shared memory/tiling e testare altre
   matrici, inclusi casi difficili; il pivoting parziale è una possibile
   estensione per la stabilità numerica, ma modifica l'algoritmo.

## 8. Conclusioni

Sulla famiglia di matrici testata, tutte le varianti base e stream superano
il confronto con la CPU. Le mappature per blocco e 2D sono molto più efficaci
di `1d_thread` sui dataset grandi; la fusione favorisce soprattutto i
dataset piccoli nelle misure base. Nel profiling base la tile `32x8` è la
migliore fra quelle disponibili per i dataset medio-grandi, con una sweep
incompleta per `N=4000`.

Gli stream mantengono la correttezza, ma i dati disponibili **non dimostrano
un miglioramento attribuibile alla concorrenza**: le mediane sono spesso
peggiori e il confronto non è stato eseguito in condizioni controllate sullo
stesso nodo. Le cause delle differenze restano ipotesi da verificare con
misure ripetute e profiling adeguato.
