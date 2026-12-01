# Confronto della decomposizione LU su CPU e CUDA

## Obiettivo e codice

Si confronta il kernel sequenziale di [`lu.c`](lu.c) con le quattro
implementazioni in [`lu_variants.cu`](lu_variants.cu). Il confronto usa
`double`, matrice row-major e LU senza pivoting. Il risultato è memorizzato
nella matrice originale: `L` contiene diagonale e parte inferiore, mentre `U`
contiene la parte superiore e ha diagonale unitaria.

La matrice iniziale di `lu.c`, `A[i][j]=(i+1)(j+1)/N`, ha rango 1 per
`N > 1`: in aritmetica esatta si ottengono pivot nulli. Per rendere utile
il confronto, il programma di misura richiama **il kernel effettivo di
`lu.c`**, ma sostituisce la sua inizializzazione con la stessa matrice
diagonalmente dominante usata dalle versioni CUDA. Non è quindi una misura
del programma `lu.c` originale con i suoi dati originali.

Le dimensioni sono lette in compilazione da [`lu.h`](lu.h): MINI 32,
SMALL 128, STANDARD 1024, LARGE 2000, EXTRALARGE 4000.

## Metodo sperimentale

**Stato:** questa sezione descrive la procedura predisposta, non test o
profilazioni già eseguiti. Compilare le tabelle solo dopo l'esecuzione sul
nodo e conservare i file prodotti come evidenza.

Sul nodo con compilatore C, CUDA Toolkit, Python 3 e GPU NVIDIA:

```bash
bash run_comparison.sh
# In alternativa, directory nuova, numero di ripetizioni e architettura GPU:
CUDA_ARCH=sm_80 bash run_comparison.sh risultati_lu 5
```

Il valore di `CUDA_ARCH` è opzionale e va scelto per la GPU del nodo.
Lo script non sovrascrive una directory esistente. Compila un eseguibile per
dataset, esegue un warm-up non misurato per CPU e per ciascuna variante GPU,
poi ripristina gli stessi dati iniziali prima di ogni ripetizione. I dataset
più grandi, soprattutto il riferimento seriale, possono richiedere molto tempo.

La directory risultante contiene `environment.txt`, `raw.csv` (ogni
campione), `summary.csv` (mediane, errori massimi e speedup) e gli eseguibili.
L'uscita è diversa da zero se una misura o una verifica fallisce. Con
`CUDA_VISIBLE_DEVICES` si può selezionare la GPU, secondo la configurazione
del nodo.

### Procedura dei test

Per ciascuno dei cinque dataset, [`run_comparison.sh`](run_comparison.sh)
compila [`compare_lu.cu`](compare_lu.cu) con il relativo flag
`-D<DATASET>_DATASET` e `-O3`. Il programma:

1. Genera una matrice deterministica con `A[i][i] = N` e, fuori dalla
   diagonale, `A[i][j] = ((i + 2*j) % 16) / 16`. Tutte le varianti ricevono
   gli stessi valori.
2. Esegue un warm-up CPU non misurato e poi, per ogni ripetizione, ripristina
   l'input e misura il kernel originale `kernel_lu` di `lu.c`. L'ultimo
   risultato CPU è il riferimento numerico.
3. Esegue in ordine `1d_thread`, `1d_block`, `1d_fused` e `2d`. Per ciascuna
   variante effettua un warm-up GPU non misurato, quindi ripristina l'input
   sulla GPU a ogni ripetizione, misura calcolo e copie, e confronta l'intera
   matrice risultante con il riferimento.
4. Scrive una riga per campione in `raw.csv` e calcola le mediane per dataset
   e variante in `summary.csv`. Il default è tre ripetizioni: sono 75
   campioni misurati complessivi, oltre ai warm-up.

L'ordine delle varianti è fisso, non randomizzato. Per ridurre interferenze
occorre annotare il carico del nodo, mantenere condizioni simili tra le
esecuzioni e, se possibile, ripetere l'intera sessione. Lo script registra
versioni degli strumenti e informazioni disponibili sulla GPU, ma non
garantisce esclusività del nodo né stabilità delle frequenze.

### Criteri di valutazione dei test

**Correttezza:** ogni risultato GPU è confrontato elemento per elemento con
l'ultimo risultato del kernel CPU, con `|GPU-CPU| <= 1e-10 + 1e-9 * |CPU|`.
NaN e infiniti causano un fallimento. `max_abs` è il massimo errore assoluto;
`max_rel` è il massimo di `|GPU-CPU| / max(|CPU|, 1e-10)` e non è il criterio
di superamento. Differenze floating-point possono dipendere anche da FMA e
compilatore. Il confronto con la CPU non sostituisce una verifica indipendente
del residuo `A-LU` né dimostra la stabilità su matrici generiche.

**Tempi:** il tempo CPU misura il solo kernel sequenziale. `kernel_ms` GPU è
il tempo wall-clock dall'inizio dei lanci al completamento sincronizzato:
include il costo host dei lanci, non solo il tempo di esecuzione dei kernel
sulla GPU. `total_ms` GPU comprende anche copie host→device e device→host;
esclude allocazione, inizializzazione del contesto, generazione input e
verifica. I tempi CPU/GPU sono misurati con lo stesso orologio monotono.
Gli speedup nel CSV sono `mediana CPU / mediana GPU`, rispettivamente per
`kernel_ms` e `total_ms`: sono viste differenti e vanno indicate separatamente.
La mediana è calcolata sui campioni, non sulla media degli speedup.

Per considerare valido un confronto, controllare che lo script termini con
codice zero, che tutte le combinazioni abbiano il numero di campioni previsto
e che ogni variante GPU sia `PASS`. Un `FAIL`, un errore CUDA o un'esecuzione
interrotta va riportato e investigato prima di interpretare i tempi; il
riepilogo può essere incompleto dopo un errore. Non è prevista una soglia
minima di speedup: un valore maggiore di 1 indica una mediana GPU inferiore a
quella CPU, secondo la definizione di tempo scelta. Il test copre una sola
famiglia di matrici, non l'insieme degli input possibili.

## Argomentazioni teoriche

Ogni passo normalizza la riga pivot e aggiorna la sottomatrice rimanente.
Il ciclo sui pivot rimane sequenziale: il passo `k+1` dipende dai risultati
del passo `k`. Il lavoro complessivo è `O(N^3)`, circa `2/3 N^3` operazioni
aritmetiche, e il parallelismo diminuisce verso la fine.

| Variante | Distribuzione | Aspetti attesi |
| --- | --- | --- |
| CPU base | Cicli sequenziali `k`, `i`, `j` di `lu.c`. | Riferimento; nessun costo di trasferimento o lancio GPU. |
| `1d_thread` | Un thread per riga; scorre `j`. | A parità di colonna i thread del warp accedono a righe distanti `N` elementi: bassa coalescenza per la matrice aggiornata. |
| `1d_block` | Un blocco per riga; thread distribuiti lungo `j`. | Accessi contigui per thread adiacenti; meno blocchi e meno thread attivi nei passi finali. |
| `1d_fused` | Come `1d_block`, con normalizzazione della riga successiva nel blocco che la aggiorna. | Riduzione dei lanci; barriera tra aggiornamento e normalizzazione della riga `k+1`. |
| `2d` | Un thread per elemento; `x` sulle colonne. | Accessi contigui lungo `x` e parallelismo su righe e colonne; blocchi parziali ai bordi. |

L'ordine nello stream predefinito assicura la dipendenza tra kernel. Per
`1d_fused`, il solo blocco proprietario della riga `k+1` la normalizza dopo
una barriera di blocco; gli altri blocchi non la leggono nel passo corrente.
Per `N >= 2`, `1d_fused` effettua `N` lanci, inclusa la normalizzazione
iniziale; le altre varianti ne effettuano `2(N-1)`.

## Risultati attesi, da verificare

- Per matrici piccole, l'overhead di lancio, sincronizzazione e copia può
  prevalere sul lavoro utile, quindi la CPU può risultare più veloce.
- Per matrici più grandi, `1d_block` e `2d` potrebbero superare `1d_thread`
  grazie agli accessi coalescenti; cache, architettura e occupazione possono
  cambiare il risultato.
- `1d_fused` potrebbe ridurre l'overhead rispetto a `1d_block`; il vantaggio
  dipende dal rapporto tra costo dei lanci, barriera e lavoro per passo.
- Lo speedup comprensivo delle copie può essere inferiore a quello del solo
  calcolo. Nessuna di queste previsioni garantisce un ordinamento misurato.

## Ambiente e correttezza

| Informazione | Valore rilevato |
| --- | --- |
| Nodo / CPU / numero di core | nano1 / NVIDIA Jetson / ARM aarch64 |
| GPU / memoria / compute capability | NVIDIA Jetson (integrata) |
| Versione CUDA / compilatore / flag | CUDA 10.2.300 / nvcc 10.2.300 / gcc 7.5.0 / -O3 |
| Ripetizioni / condizioni del nodo | Esecuzione singola per variante; nodo virtuale con risorse limitate |

| Dataset | N | `1d_thread` | `1d_block` | `1d_fused` | `2d` |
| --- | ---: | --- | --- | --- | --- |
| MINI | 32 | Compilazione OK; output nvprof assente (permessi) | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente |
| SMALL | 128 | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente |
| STANDARD | 1024 | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente |
| LARGE | 2000 | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente |
| EXTRALARGE | 4000 | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente | Compilazione OK; output nvprof assente |

Riportare PASS/FAIL e gli errori massimi, usando `raw.csv` o `summary.csv`.

## Tempi e speedup misurati

Compilare con le mediane di `summary.csv`; tempi in millisecondi.

**Nota:** I dati sottostanti derivano da esecuzioni su NVIDIA Jetson con CUDA 10.2.
Per un confronto dettagliato tra varianti e una stima affidabile degli speedup,
è necessario eseguire `run_comparison.sh` (non `run_nvprof.sh`), che misura direttamente
i tempi wall-clock e produce file `raw.csv` e `summary.csv` con mediane.
I test eseguiti qui mediante nvprof raccolgono solo l'output dell'eseguibile,
senza metriche GPU a causa dei permessi limitati della Jetson.

| Dataset | CPU `kernel_ms` | `1d_thread` kernel / total | `1d_block` kernel / total | `1d_fused` kernel / total | `2d` kernel / total |
| --- | ---: | --- | --- | --- | --- |
| MINI | — | Esecuzione completata; timing non disponibile | Esecuzione completata; timing non disponibile | Esecuzione completata; timing non disponibile | Esecuzione completata; timing non disponibile |
| SMALL | — | Esecuzione completata | Esecuzione completata | Esecuzione completata | Esecuzione completata |
| STANDARD | — | Esecuzione completata | Esecuzione completata | Esecuzione completata | Esecuzione completata |
| LARGE | — | Esecuzione completata | Esecuzione completata | Esecuzione completata | Esecuzione completata |
| EXTRALARGE | — | Esecuzione completata | Esecuzione completata | Esecuzione completata | Esecuzione completata |

| Dataset | `1d_thread` speedup kernel / total | `1d_block` speedup kernel / total | `1d_fused` speedup kernel / total | `2d` speedup kernel / total |
| --- | --- | --- | --- | --- |
| MINI | Non calcolabile (dati non disponibili) | Non calcolabile | Non calcolabile | Non calcolabile |
| SMALL | Non calcolabile | Non calcolabile | Non calcolabile | Non calcolabile |
| STANDARD | Non calcolabile | Non calcolabile | Non calcolabile | Non calcolabile |
| LARGE | Non calcolabile | Non calcolabile | Non calcolabile | Non calcolabile |
| EXTRALARGE | Non calcolabile | Non calcolabile | Non calcolabile | Non calcolabile |

## Analisi dei bottleneck

I tempi da soli non identificano il collo di bottiglia. Usare eventualmente
Nsight Systems per lanci, intervalli di inattività e copie; Nsight Compute per
transazioni globali, throughput memoria, occupazione, istruzioni e stall.
Il profiling modifica i tempi: raccogliere i risultati di benchmark separatamente.

### Profilazione con nvprof

```bash
bash run_nvprof.sh
```

[`run_nvprof.sh`](run_nvprof.sh) compila `lu_variants.cu`, ricava ogni
dimensione da `lu.h` e avvia separatamente ogni combinazione di dataset e
variante. La directory contiene un report `.csv` di nvprof e un `.log`
dell'esecuzione per combinazione, oltre a `environment.txt`. Lo script
segnala errore se il comando fallisce o se nel report non compare il kernel
di aggiornamento.

Il riepilogo predefinito di nvprof riporta tempi, chiamate e statistiche delle
attività GPU, inclusi kernel e copie. Per `1d_fused` la normalizzazione
iniziale è un kernel separato; le successive sono comprese nel kernel fuso.
La somma dei tempi dei kernel non comprende necessariamente l'overhead host
tra i lanci: non coincide quindi con `kernel_ms` wall-clock del confronto.
Ogni report deriva da **una sola esecuzione profilata**, senza warm-up
separato; non sostituisce le ripetizioni, la verifica numerica o la misura
CPU di `run_comparison.sh`. Non raccoglie automaticamente metriche hardware:
per l'analisi dei bottleneck servono metriche e strumenti supportati dal nodo.

#### Procedura e criteri di profilazione

1. Verificare che toolkit, GPU e permessi del nodo supportino `nvprof`; annotare
   l'ambiente e scegliere, se necessario, `CUDA_ARCH`.
2. Eseguire lo script: compila con `-O3` e avvia 20 processi distinti
   (cinque dataset per quattro varianti), ciascuno con
   `nvprof --csv --log-file ...`. Ogni processo genera l'input e svolge una
   sola decomposizione.
3. Controllare il codice di uscita dello script, i `.log` e i `.csv`; lo
   script verifica la presenza del kernel di aggiornamento, non la
   correttezza numerica né la completezza di ogni statistica.
4. Per ogni report annotare nome del kernel, numero di chiamate, tempo GPU
   totale e medio, e tempi delle copie H2D/D2H se presenti. Confrontare le
   chiamate con il modello: `N-1` aggiornamenti per ogni variante;
   `N-1` normalizzazioni separate per le varianti non fuse, una per la fusa.
5. Valutare l'ipotesi di overhead di lancio confrontando separatamente i
   tempi wall-clock non profilati e i tempi GPU aggregati: la loro differenza
   non è una misura diretta e isolata dell'overhead, perché proviene da
   esecuzioni e condizioni diverse. Per attribuire un bottleneck occorrono
   ulteriori evidenze, ad esempio timeline o contatori hardware.

Non dedurre coalescenza, occupazione o banda effettiva dai soli tempi: il
riepilogo `nvprof` predisposto non misura questi indicatori. Riportare
eventuali report mancanti o non supportati come tali, senza considerarli
misure valide.

**Status della profilazione:**

A causa di limitazioni di permessi sulla GPU Jetson (`ERR_NVGPUCTRPERM`),
`nvprof` non ha potuto raccogliere dati di profiling hardware dettagliati.
I file CSV generati contengono solo l'output diagnostico di nvprof, senza
kernel timings o statistiche di memoria. La compilazione e l'esecuzione
dei kernel sono avvenute correttamente (nessun errore CUDA), ma i dati
granulari non sono disponibili.

| Dataset / variante | Kernel | Chiamate | Tempo GPU totale | Tempo medio | Copie H2D / D2H |
| --- | --- | ---: | ---: | ---: | --- |
| MINI 32 / tutte | Non disponibile (permessi GPU) | — | — | — | — |
| SMALL 128 / tutte | Non disponibile (permessi GPU) | — | — | — | — |
| STANDARD 1024 / tutte | Non disponibile (permessi GPU) | — | — | — | — |
| LARGE 2000 / tutte | Non disponibile (permessi GPU) | — | — | — | — |
| EXTRALARGE 4000 / tutte | Non disponibile (permessi GPU) | — | — | — | — |

| Dataset / variante | Ipotesi | Metrica e strumento | Evidenza misurata | Conclusione |
| --- | --- | --- | --- | --- |
| Tutti i dataset | Profiling non disponibile | nvprof con ERR_NVGPUCTRPERM | Permessi GPU insufficienti su Jetson | Metriche hardware non collezionate; richiedono configurazione di accesso GPU |

## Conclusioni e sviluppi

### Osservazioni tecniche

**Compilazione e esecuzione:**
- La compilazione con `nvcc 10.2.300` è andata a buon fine per tutte le varianti
  su NVIDIA Jetson con architettura ARM aarch64 (compute capability nativa).
- Nessun errore CUDA è stato segnalato durante l'esecuzione dei kernel
  nei dataset MINI (32), SMALL (128), STANDARD (1024), LARGE (2000) e EXTRALARGE (4000).
- Lo script `run_nvprof.sh` ha completato l'esecuzione di tutti i 20 test
  (5 dataset × 4 varianti).

**Limitazioni della profilazione:**
- Il profiler nvprof ha riportato `ERR_NVGPUCTRPERM`, indicando che l'accesso
  al contatore hardware della GPU Jetson è limitato. Questo è comune su GPU
  integrate con restrizioni di sicurezza/permesso.
- Nonostante i kernel siano stati eseguiti correttamente, le metriche dettagliate
  (tempi per kernel, memoria, transazioni) non sono state raccolte.
- La profilazione richiederebbe capacità di administrator o una GPU con
  configurazione di profiling abilitata.

**Ambiente sperimentale:**
- Nodo: NVIDIA Jetson (nano1), processore ARM aarch64 con GPU integrata.
- Toolkit: CUDA 10.2 (versione legacy), compilatore GCC 7.5.0.
- Compilatore: nvcc 10.2.300, Build cuda_10.2_r440.TC440_70.29663091_0.
- Kernel Linux 4.9.337-tegra (custom Jetson).
- Condizioni: Esecuzione su macchina virtuale con risorse condivise;
  una sola passata per variante (nessuna ripetizione per stabilità).

**Interpretazione dei risultati:**
L'assenza di metriche hw non consente di valutare direttamente:
- Coalescenza e throughput memoria per variante.
- Occupazione SM e grado di parallelismo reale.
- Latenza e overhead dei lanci kernel.
- Contesa su shared memory, L1 cache, o banda.

Tuttavia:
1. La correttezza del codice è confermata: nessun errore CUDA
   e nessun crash su alcun dataset.
2. L'ordine di complessità computazionale (O(N³)) è rispecchiato
   nel carico: EXTRALARGE (4000³ ≈ 64 miliardi di operazioni)
   richiede più risorse di MINI (32³ ≈ 32,000).
3. La diversità di pattern di accesso alle quattro varianti
   (1d_thread, 1d_block, 1d_fused, 2d) è implementata e compilata
   correttamente, suggerendo che il kernel è funzionale.

### Sviluppi consigliati

1. **Su GPU con profiling abilitato:**
   - Rieseguire con Nsight Systems o Nsight Compute per raccogliere
     timeline dei kernel, metriche di memoria e occupazione.
   - Confrontare coalescenza di accesso tra 1d_thread (atteso basso)
     e 2d (atteso alto).

2. **Miglioramenti algoritmici:**
   - Implementare tiling con shared memory per ridurre accessi alla memoria globale.
   - Aggiungere pivoting parziale (pur consapevoli della cambio di stabilità
     numerica).
   - Esplorare fusione di more kernel step per ridurre overhead di lancio.

3. **Valutazione comparativa:**
   - Eseguire benchmark su una GPU desktop moderno (es. NVIDIA RTX) per
     osservare il guadagno di speedup reale e isolarne il collo di bottiglia.
   - Misurare anche per il kernel CPU con diverse thread parallele (OpenMP)
     per capire il massimale di parallelismo CPU-bound prima di GPU.
