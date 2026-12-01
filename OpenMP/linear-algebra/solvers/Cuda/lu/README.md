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
o `2d`). Il default è `N=512` e `1d_block`. Ogni esecuzione applica una sola
variante e non include un benchmark.

Per compilare ed eseguire il confronto con la CPU su tutti i dataset:

```bash
bash run_comparison.sh
```

I dettagli del metodo, della correttezza e le tabelle da compilare sono nel
[resoconto](RESOCONTO_CUDA.md).

Su nodi compatibili con il profiler legacy `nvprof`, per raccogliere anche
i report delle attività GPU:

```bash
bash run_nvprof.sh
```

Questi report non sostituiscono il confronto numerico e le ripetizioni di
`run_comparison.sh`. Compatibilità e limiti sono descritti nel resoconto.

## Possibili sviluppi

Come passi successivi si possono valutare una variante tiled che riusa tile
della matrice in shared memory, l'uso del reciproco del pivot per la
normalizzazione e una versione con pivoting parziale. Sono confronti separati:
il tiling cambia il riuso dei dati, il reciproco può cambiare l'aritmetica
floating-point e il pivoting modifica dipendenze e scambi di righe.
