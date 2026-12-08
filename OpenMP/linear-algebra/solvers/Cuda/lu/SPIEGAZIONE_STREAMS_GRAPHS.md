# LU CUDA: stream e CUDA Graphs

Questa guida spiega le versioni [con stream](lu_variants_streams.cu) e
[con CUDA Graphs](lu_variants_graphs.cu), confrontandole con la
[versione originale](lu_variants.cu). L'obiettivo è capire sia il codice sia
il motivo per cui le modifiche potrebbero, o potrebbero non, migliorare le
prestazioni.

## 1. Il problema comune: la LU senza pivoting

I tre programmi eseguono la stessa decomposizione LU su una matrice quadrata
`A`, modificata direttamente in memoria. Non cercano un pivot migliore e non
scambiano righe: assumono che i pivot necessari siano diversi da zero. La
matrice iniziale del programma è scelta per soddisfare questa ipotesi.

Al passo `k`, il pivot è `A[k][k]` e la riga pivot è la riga `k`. Il lavoro
consiste in:

1. **Normalizzare la riga pivot**: per ogni `j > k`, calcolare
   `A[k][j] = A[k][j] / A[k][k]`.
2. **Aggiornare la sottomatrice**: per ogni `i > k` e `j > k`, calcolare
   `A[i][j] = A[i][j] - A[i][k] * A[k][j]`, usando la riga appena normalizzata.

Il risultato contiene i fattori nella stessa matrice: la parte triangolare
inferiore, diagonale inclusa, rappresenta `L`; la parte superiore rappresenta
`U`, la cui diagonale è implicitamente unitaria.

### Dove sono le dipendenze?

All'interno di un passo, molte celle della sottomatrice possono essere
aggiornate in parallelo. Tuttavia, devono prima avere a disposizione la riga
pivot normalizzata. Inoltre, il passo successivo dipende dai risultati del
passo corrente.

```text
normalizzazione riga k
          |
          v
aggiornamenti delle righe i > k, potenzialmente paralleli
          |
          v
passo k+1: servono i dati aggiornati
```

Non si possono quindi lanciare tutti i passi `k` contemporaneamente senza
gestire queste dipendenze. Stream e graph affrontano aspetti diversi del
problema: i primi permettono di organizzare operazioni potenzialmente
concorrenti; i secondi permettono di descrivere e riutilizzare una sequenza
di operazioni con le sue dipendenze.

### Le quattro mappature

Tutti i programmi accettano le stesse varianti:

| Nome | Distribuzione del lavoro |
| --- | --- |
| `1d_thread` | Un thread aggiorna una riga, scorrendo le colonne. |
| `1d_block` | Un blocco aggiorna una riga; i suoi thread si dividono le colonne. |
| `1d_fused` | Come `1d_block`, ma l'aggiornamento della riga `k+1` e la sua successiva normalizzazione sono combinati. |
| `2d` | I thread sono distribuiti su righe e colonne della sottomatrice. |

Nella variante fusa la riga 0 viene normalizzata inizialmente; a ogni passo
la riga `k+1` viene aggiornata e poi normalizzata. Un `__syncthreads()` fa
attendere ai thread del blocco il completamento dell'aggiornamento di quella
riga prima di normalizzarla.

## 2. Cosa sono gli stream CUDA?

Uno **stream** è una sequenza ordinata di operazioni CUDA. Operazioni inserite
nello stesso stream rispettano il loro ordine; operazioni in stream diversi
possono essere eseguite contemporaneamente se le dipendenze, l'hardware e le
risorse disponibili lo permettono. Due stream **non garantiscono** quindi
che due kernel girino davvero in parallelo.

La sintassi di lancio permette di scegliere lo stream:

```cpp
kernel<<<grid, block, shared_memory_bytes, stream>>>(argomenti);
```

Il quarto parametro è lo stream; in questi file il terzo è `0` perché non
viene richiesta memoria shared dinamica.

### Gli eventi: coordinare due stream

Un evento CUDA può indicare che uno stream è arrivato a un determinato punto:

```cpp
cudaEventRecord(evento, stream_produttore);
cudaStreamWaitEvent(stream_consumatore, evento, 0);
```

Il secondo comando inserisce un'attesa **nello stream consumatore**: le sue
operazioni successive non possono superarla prima che sia completato il
lavoro del produttore precedente alla registrazione dell'evento. Non è una
barriera che ferma immediatamente la CPU.

## 3. Come funziona `lu_variants_streams.cu`

La funzione `run_lu` crea due stream e due eventi di sincronizzazione:

```cpp
cudaStream_t pivot_stream, rest_stream;
cudaEvent_t pivot_ready, rest_done;
```

Gli eventi sono creati con `cudaEventDisableTiming`: qui servono a esprimere
dipendenze, non a misurare tempi.

### Come viene diviso il lavoro

Per ogni passo `k`, le righe da aggiornare sono divise in due gruppi:

| Stream | Righe aggiornate |
| --- | --- |
| `pivot_stream` | Solo la riga `k+1`, cioè la futura riga pivot. |
| `rest_stream` | Le righe da `k+2` a `N-1`, se presenti. |

Per esempio, con `N=5` e `k=0`, il primo stream aggiorna la riga 1 e il
secondo le righe 2, 3 e 4. I due gruppi scrivono righe diverse e leggono
la stessa riga pivot 0. Le operazioni possono quindi sovrapporsi una volta
pronta la riga pivot, ma la sovrapposizione effettiva non è garantita.

Nel ciclo sulle due parti, `row_offset` individua la prima riga del gruppo
rispetto a `k+1` e `row_count` indica quante righe assegnargli. Quando resta
solo la riga `k+1`, il secondo gruppo è vuoto e il relativo kernel non viene
lanciato. I kernel 1D e 2D ricevono questi parametri, o l'offset necessario,
per lavorare sulla porzione assegnata.

### Ordine delle operazioni

Per una variante **non fusa**, il passo funziona così:

1. `pivot_stream` attende `rest_done` del passo precedente, se esiste. Il
   proprio lavoro precedente è già ordinato nello stesso stream.
2. `pivot_stream` normalizza la riga `k` e registra `pivot_ready`.
3. `rest_stream` attende `pivot_ready`. Anche il kernel successivo su
   `pivot_stream` è ordinato dopo la normalizzazione.
4. I due stream aggiornano rispettivamente la riga `k+1` e le righe restanti.
5. `rest_stream` registra `rest_done`; al passo successivo `pivot_stream`
   attende questo evento prima di procedere.

```text
passo k, versione non fusa

pivot_stream: [attesa rest_done precedente] -> [normalizza riga k]
                                                 | -> pivot_ready
                                                 v
              [aggiorna riga k+1] ---------------------> [passo k+1]
                                                            ^
rest_stream:  [attendi pivot_ready] -> [aggiorna altre righe] -> rest_done
```

La riga `k+1` e le altre righe possono essere aggiornate contemporaneamente.
Il passo successivo, però, in questa implementazione aspetta **entrambi** i
gruppi: non viene avviato immediatamente dopo il solo completamento della
riga `k+1`.

Per **`1d_fused`**, la riga 0 è normalizzata prima del ciclo. Durante ogni
passo:

- `pivot_stream` lancia `update_and_normalize` con un blocco: aggiorna la riga
  `k+1` e poi la normalizza.
- `rest_stream` usa `update_one_block_per_row` per aggiornare le altre righe;
  queste non vengono normalizzate in quel passo.
- Gli eventi e l'ordine interno agli stream garantiscono che il passo
  successivo non parta prima dei due aggiornamenti richiesti.

La normalizzazione della riga `k+1` può sovrapporsi all'aggiornamento delle
altre righe: entrambi leggono la riga `k`, ma scrivono righe diverse.

### Qual è il possibile vantaggio?

La suddivisione offre alla GPU la possibilità di eseguire contemporaneamente
lavori indipendenti. Non è però automaticamente un'ottimizzazione: vengono
aggiunti lanci e operazioni sugli eventi, la parte con la sola riga `k+1`
può essere piccola e i kernel possono contendersi le stesse risorse. Rispetto
all'originale può quindi anche essere più lenta.

Questa versione usa gli stream per dividere i **kernel**, non per
sovrapporre copie asincrone alla computazione. Le copie della matrice restano
`cudaMemcpy` esplicite; non è stata introdotta memoria host pinned.

## 4. Cosa sono i CUDA Graphs?

Un **CUDA Graph** è una rappresentazione di operazioni GPU e delle dipendenze
tra di esse. Puoi immaginarlo come un diagramma:

- un **nodo** descrive un'operazione, per esempio il lancio di un kernel;
- una **freccia** indica che un'operazione deve attendere un'altra.

In generale, un graph può avere rami indipendenti. Non rende però parallele
operazioni che hanno una dipendenza tra loro. Nel programma qui analizzato,
le operazioni sono acquisite da **un solo stream**, quindi formano una
sequenza ordinata, non due rami paralleli.

### Perché può essere utile?

Senza graph, la CPU attraversa il ciclo su `k` e invia separatamente alla GPU
molti lanci di kernel. Ogni lancio comporta un certo lavoro di gestione da
parte del programma e del runtime.

Con un graph, si descrive prima la sequenza, la si prepara per l'esecuzione
e poi la si può avviare con una chiamata `cudaGraphLaunch`. Il possibile
vantaggio è ridurre l'overhead di invio della sequenza, soprattutto se la
stessa struttura viene eseguita più volte.

**Il graph non è un nuovo kernel** e non elimina i kernel al suo interno: la
GPU continua a eseguire le operazioni registrate rispettandone le dipendenze.
Non cambia la formula della LU e non elimina le dipendenze tra passi.

Un'analogia: invece di comunicare ogni volta una ricetta istruzione per
istruzione, si prepara una scheda con le istruzioni e si chiede di eseguirla.
Le istruzioni restano le stesse; cambia come vengono organizzate e avviate.

### Le tre fasi

1. **Costruzione**: si definiscono nodi e dipendenze. In questo programma si
   usa la *stream capture*: CUDA registra le operazioni inviate a uno stream.
2. **Istanziazione**: CUDA prepara una forma eseguibile del graph, indicata
   dal tipo `cudaGraphExec_t`. La preparazione ha un costo.
3. **Esecuzione**: `cudaGraphLaunch` avvia il graph eseguibile; lo stesso
   oggetto può essere lanciato di nuovo.

La cattura **non esegue** i kernel registrati: costruisce la descrizione del
lavoro. L'esecuzione avviene successivamente, quando viene lanciato il graph.
Il graph rappresenta operazioni e parametri, non una copia dei valori della
matrice: nel codice registra anche il valore del puntatore device `A`.
Quell'allocazione deve quindi rimanere valida durante le esecuzioni.

## 5. Come funziona `lu_variants_graphs.cu`

### 5.1 Creazione e cattura

La funzione `create_lu_graph` crea uno stream e avvia la cattura:

```cpp
cudaStreamCreate(&stream);
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
```

Poi il ciclo host su `k` prepara i lanci di normalizzazione e aggiornamento,
usando quello stream. Durante la cattura, questi lanci diventano nodi del
graph invece di eseguire subito la LU. Il ciclo è eseguito dalla CPU **una
volta durante la costruzione**; non viene rieseguito dalla CPU a ogni replay
del graph.

Per una variante non fusa, la struttura logica è:

```text
[normalizza 0] -> [aggiorna 0] -> [normalizza 1] -> [aggiorna 1] -> ...
```

Le frecce derivano dall'ordine nello stream catturato. Per `N` righe ci sono
`N-1` passi e `2(N-1)` lanci di kernel registrati.

Per `1d_fused`, la struttura è invece:

```text
[normalizza 0] -> [aggiorna 0 e normalizza 1]
               -> [aggiorna 1 e normalizza 2] -> ...
```

In questo caso si registrano `N` lanci: uno iniziale e `N-1` fusi. È la
fusione a ridurre il numero di kernel rispetto alle varianti non fuse; il
graph, da solo, non fonde questi kernel.

### 5.2 Fine della cattura e istanziazione

```cpp
cudaStreamEndCapture(stream, &graph);
cudaGraphInstantiate(&executable, graph, NULL, NULL, 0);
cudaGraphDestroy(graph);
cudaStreamDestroy(stream);
return executable;
```

`cudaStreamEndCapture` restituisce la descrizione del graph.
`cudaGraphInstantiate` crea l'oggetto eseguibile. Il codice distrugge poi la
descrizione originale e lo stream usato per la cattura: mantiene
`executable`, che verrà lanciato e infine distrutto con
`cudaGraphExecDestroy`.

### 5.3 Esecuzione e ripetizioni

Nel `main` il graph viene costruito **una volta**. Poi, per ogni ripetizione:

```cpp
cudaMemcpy(device_A, host_A, bytes, cudaMemcpyHostToDevice);
cudaGraphLaunch(graph, 0);
```

Il codice registra anche eventi di timing e attende il completamento del graph
prima di passare alla ripetizione successiva. `0` indica lo stream predefinito
usato per il lancio. Dopo tutte le ripetizioni, la matrice risultante
dell'ultima viene copiata sulla CPU.

La copia host-to-device **non fa parte del graph catturato**: è eseguita
esplicitamente prima di ogni lancio. Serve perché la LU modifica la matrice
in-place: senza ripristino, la ripetizione successiva partirebbe dal
risultato della precedente, non dagli stessi dati iniziali.

`--repetitions R` permette quindi di riutilizzare il graph `R` volte, ma
**non elabora `R` matrici diverse** e non esegue le ripetizioni in parallelo.
Il numero predefinito è 1. Il valore della matrice iniziale rimane sulla CPU
fino alla copia finale, mentre la stessa allocazione device viene riutilizzata.
Se si avvia di nuovo il programma come processo separato, il graph viene
costruito di nuovo.

### 5.4 Quando può convenire?

L'istanziazione ha un costo iniziale. Ripetendo il graph, questo costo può
essere ammortizzato sui lanci successivi. Se invece lo si costruisce per
eseguirlo una sola volta, tale costo può superare il risparmio ottenuto.
Anche quando viene riutilizzato, un miglioramento non è garantito: dipende
tra l'altro dal numero e dalla durata dei kernel, dalla GPU e dal runtime.

## 6. Memoria: nessuna delle due versioni usa UVM

Entrambi i programmi usano:

- `malloc` / `free` per la matrice host ordinaria;
- `cudaMalloc` / `cudaFree` per la matrice device;
- `cudaMemcpy` per le copie esplicite tra le due.

Non usano `cudaMallocHost` per memoria host pinned, né `cudaMallocManaged`
per UVM. Uno stream o un graph **non richiedono** di per sé UVM.
`pivot_row` è un indirizzo nella matrice device: la CPU ne calcola il valore
e lo passa al kernel, senza dereferenziarlo. Il kernel lo usa sulla GPU.

## 7. Compilazione, esecuzione e misure

Dalla directory di questa guida:

```bash
nvcc -O3 -o lu_variants lu_variants.cu
nvcc -O3 -o lu_variants_streams lu_variants_streams.cu
nvcc -O3 -o lu_variants_graphs lu_variants_graphs.cu

./lu_variants 1024 1d_block 128
./lu_variants_streams 1024 1d_block 128
./lu_variants_graphs 1024 1d_block 128 --repetitions 10
./lu_variants_graphs 1024 2d 32 8 --repetitions 10
```

Il flag delle ripetizioni è opzionale e va alla fine. Per `2d`, i due numeri
sono le dimensioni del blocco di aggiornamento; la normalizzazione continua
a usare il numero di thread predefinito.

### Cosa significano i tempi?

La riga comune è `TIMING,host_kernel_ms,host_total_ms,gpu_event_ms`, ma
bisogna interpretarla considerando il programma:

| Misura | Originale | Stream | Graph |
| --- | --- | --- | --- |
| `host_kernel_ms` | Tempo host di lanci e sincronizzazione. | Include anche creazione e distruzione dei due stream e dei loro eventi di sincronizzazione. | Somma dei tempi host dei `R` lanci e delle relative attese; esclude setup e copie. |
| `host_total_ms` | Copia H2D, calcolo e copia D2H. | Come originale, inclusa la gestione degli stream. | Setup del graph, `R` copie H2D, `R` esecuzioni e una copia D2H finale. |
| `gpu_event_ms` | Intervallo tra eventi GPU attorno alla sequenza di kernel. | Intervallo tra eventi su `pivot_stream`, inclusa l'attesa dell'altro stream. | Somma degli intervalli tra eventi per i `R` lanci, escluse le copie. |

H2D significa host-to-device; D2H significa device-to-host. Un intervallo
misurato con CUDA events non è necessariamente la somma dei soli tempi dei
kernel: può includere tempi di attesa o inattività della GPU.

Il programma graph stampa anche `GRAPH_SETUP,<ms>,REPETITIONS,<R>`:
`GRAPH_SETUP` misura il tempo host di creazione dello stream di cattura,
acquisizione, istanziazione e distruzione delle risorse temporanee.
`host_total_ms` lo include; `host_kernel_ms` e `gpu_event_ms` no.

Per confrontare le prestazioni:

1. Usare la stessa matrice, `N`, variante, blocco e dispositivo.
2. Ripetere le misure e confrontare statistiche come la mediana; considerare
   separatamente eventuali effetti di avvio e riscaldamento.
3. Per il graph, dividere `host_kernel_ms` e `gpu_event_ms` per `R` se si
   vuole una media per esecuzione; riportare anche `GRAPH_SETUP`.
4. Confrontare i **totali** solo per carichi equivalenti: nel graph con
   `R > 1` il totale include più copie H2D e più esecuzioni, ma una sola
   copia D2H. Non è direttamente confrontabile con un singolo run originale.
5. Verificare l'intera matrice contro un riferimento numerico: il valore
   `A[1][1]` stampato dai programmi è solo un'indicazione, non una verifica
   completa. `Benchmark/run_comparison_streams.sh` confronta l'intera matrice
   della versione stream con il riferimento CPU; lo script originale non
   verifica automaticamente la versione graph.

Non sono disponibili qui misure GPU che dimostrino un'accelerazione delle
due versioni. La correttezza e le prestazioni devono essere verificate sulla
toolchain e sulla GPU di destinazione.

## 8. Come raccontarlo a voce

> La LU ha parallelismo sugli elementi di un passo, ma anche dipendenze tra
> passi. Nella versione con stream divido le righe da aggiornare tra due
> code e uso eventi per rispettare le dipendenze; questo consente, ma non
> garantisce, la sovrapposizione dei kernel.
>
> Nella versione con CUDA Graph acquisisco una volta la sequenza ordinata di
> kernel, la istanzio e poi la lancio come un'unica operazione dal lato host.
> I kernel e le dipendenze restano, ma posso riutilizzare la descrizione per
> ridurre l'overhead di invio. La costruzione costa, quindi il vantaggio va
> misurato e può emergere soprattutto con più ripetizioni. Prima di ogni
> ripetizione ripristino la matrice, perché la LU la modifica in-place.
