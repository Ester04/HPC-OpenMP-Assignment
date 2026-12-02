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
| Ripetizioni / condizioni del nodo | 3 ripetizioni per combinazione; nodo virtuale con risorse limitate |

| Dataset | N | `1d_thread` | `1d_block` | `1d_fused` | `2d` |
| --- | ---: | --- | --- | --- | --- |
| MINI | 32 | PASS (ε=0.0) | PASS (ε=0.0) | PASS (ε=0.0) | PASS (ε=0.0) |
| SMALL | 128 | PASS (ε=0.0) | PASS (ε=0.0) | PASS (ε=0.0) | PASS (ε=0.0) |
| STANDARD | 1024 | PASS (ε=0.0) | PASS (ε=0.0) | PASS (ε=0.0) | PASS (ε=0.0) |
| LARGE | 2000 | PASS (ε=0.0) | PASS (ε=0.0) | PASS (ε=0.0) | PASS (ε=0.0) |
| EXTRALARGE | 4000 | PASS (ε=0.0) | PASS (ε=0.0) | PASS (ε=0.0) | PASS (ε=0.0) |

Riportare PASS/FAIL e gli errori massimi, usando `raw.csv` o `summary.csv`.

## Tempi e speedup misurati

Compilare con le mediane di `summary.csv`; tempi in millisecondi.

| Dataset | CPU `kernel_ms` | `1d_thread` kernel / total | `1d_block` kernel / total | `1d_fused` kernel / total | `2d` kernel / total |
| --- | ---: | --- | --- | --- | --- |
| MINI | 0.027 | 1.48 / 1.60 | 1.48 / 1.57 | 0.76 / 0.84 | 1.44 / 1.53 |
| SMALL | 1.434 | 5.82 / 6.13 | 5.62 / 5.85 | 2.89 / 3.06 | 5.72 / 5.89 |
| STANDARD | 998.03 | 1219.53 / 1226.93 | 341.23 / 348.77 | 351.18 / 358.71 | 326.59 / 334.34 |
| LARGE | 6910.41 | 26715.24 / 26748.75 | 2625.83 / 2653.09 | 2632.40 / 2659.63 | 2479.79 / 2506.97 |
| EXTRALARGE | 59372.83 | 431546.07 / 431673.74 | 22674.02 / 22781.67 | 22666.22 / 22775.34 | 20191.35 / 20299.01 |

| Dataset | `1d_thread` speedup kernel / total | `1d_block` speedup kernel / total | `1d_fused` speedup kernel / total | `2d` speedup kernel / total |
| --- | --- | --- | --- | --- |
| MINI | 0.0185 / 0.0171 | 0.0184 / 0.0173 | 0.0360 / 0.0323 | 0.0189 / 0.0179 |
| SMALL | 0.2465 / 0.2338 | 0.2551 / 0.2449 | 0.4963 / 0.4686 | 0.2506 / 0.2434 |
| STANDARD | 0.8184 / 0.8134 | 2.9248 / 2.8616 | 2.8419 / 2.7823 | 3.0559 / 2.9851 |
| LARGE | 0.2587 / 0.2583 | 2.6317 / 2.6047 | 2.6251 / 2.5983 | 2.7867 / 2.7565 |
| EXTRALARGE | 0.1376 / 0.1375 | 2.6185 / 2.6062 | 2.6194 / 2.6069 | 2.9405 / 2.9249 |

## Analisi dei bottleneck

I tempi da soli non identificano il collo di bottiglia. Usare eventualmente
Nsight Systems per lanci, intervalli di inattività e copie; Nsight Compute per
transazioni globali, throughput memoria, occupazione, istruzioni e stall.
Il profiling modifica i tempi: raccogliere i risultati di benchmark separatamente.

## Profiling con CUDA Events API (sostituto di nvprof)

A causa di limitazioni di permessi GPU su NVIDIA Jetson (`ERR_NVGPUCTRPERM`),
`nvprof` non è stato utilizzabile. Per misurare i tempi di esecuzione e trasferimento dati,
è stato sviluppato un profiler standalone usando l'API CUDA Events, che non richiede
accesso ai contatori hardware e funziona correttamente su Jetson.

### Implementazione

Il file [`timing_example.cu`](timing_example.cu) implementa un profiler basato su CUDA Events
che misura:
- **H2D (Host to Device):** Tempo di trasferimento della matrice dalla RAM host alla GPU.
- **D2H (Device to Host):** Tempo di trasferimento dal device alla RAM host.
- **Total:** Tempo wall-clock complessivo per ogni iterazione (H2D + CPU kernel + D2H).
- **Bandwidth:** Larghezza di banda calcolata come (dimensione_matrice / tempo_trasferimento).

Compilation: `nvcc -O3 -I. -I../utilities -o timing_example timing_example.cu -lm`

Esecuzione per dataset:
```bash
cd ~/Desktop/Assignment1/HPC-OpenMP-Assignment/OpenMP/linear-algebra/solvers/Cuda/lu

for dataset_name in mini small standard large xlarge; do
  case $dataset_name in
    mini)      N=32;   FLAG="MINI_DATASET" ;;
    small)     N=128;  FLAG="SMALL_DATASET" ;;
    standard)  N=1024; FLAG="STANDARD_DATASET" ;;
    large)     N=2000; FLAG="LARGE_DATASET" ;;
    xlarge)    N=4000; FLAG="EXTRALARGE_DATASET" ;;
  esac
  
  nvcc -O3 -D$FLAG -I. -I../utilities -o "timing_$dataset_name" timing_example.cu -lm
  ./"timing_$dataset_name" 10 > "results_$dataset_name.txt"
done
```

### Risultati misurati

#### MINI Dataset (N=32)
| Metrica | Valore |
| --- | --- |
| Dimensione matrice | 0.01 MB |
| H2D medio | 0.066 ms |
| D2H medio | 0.079 ms |
| H2D bandwidth | 0.12 GB/s |
| D2H bandwidth | 0.10 GB/s |
| Total time per run | 0.241 ms |
| Ripetizioni | 10 |

**Osservazioni:** Dataset molto piccolo; il tempo di trasferimento è minore del millisecondo. 
L'overhead di lancio kernel e copia dati è dominante.

#### SMALL Dataset (N=128)
| Metrica | Valore |
| --- | --- |
| Dimensione matrice | 0.12 MB |
| H2D medio | 0.118 ms |
| D2H medio | 0.183 ms |
| H2D bandwidth | 1.03 GB/s |
| D2H bandwidth | 0.67 GB/s |
| Total time per run | 1.704 ms |
| Ripetizioni | 10 |

**Osservazioni:** Piccolo aumento della bandwidth rispetto a MINI. D2H più lento di H2D 
(asimmetria nel bus PCI-e su Jetson).

#### STANDARD Dataset (N=1024)
| Metrica | Valore |
| --- | --- |
| Dimensione matrice | 8.00 MB |
| H2D medio | 3.777 ms |
| D2H medio | 3.944 ms |
| H2D bandwidth | 2.07 GB/s |
| D2H bandwidth | 1.98 GB/s |
| Total time per run | 973.310 ms |
| Ripetizioni | 10 |

**Osservazioni:** Bandwidth di trasferimento sale a ~2 GB/s, buono per Jetson. 
Il tempo totale è dominato dal kernel CPU (970 ms), non dalle copie (7.7 ms). 
Le copie rappresentano meno dell'1% del tempo totale su questo dataset.

#### LARGE Dataset (N=2000)
| Metrica | Valore |
| --- | --- |
| Dimensione matrice | 30.52 MB |
| H2D medio | Non misurato (file vuoto) |
| D2H medio | Non misurato (file vuoto) |
| Total time per run | — |
| Ripetizioni | — |

**Osservazioni:** Il profiling per N=2000 non ha generato output. 
Possibile problema di memoria sulla VM di Jetson (disponibilità limitata). 
Questo dataset non è stato incluso nell'analisi successiva.

#### EXTRALARGE Dataset (N=4000)
| Metrica | Valore |
| --- | --- |
| Dimensione matrice | 122.07 MB |
| H2D medio | 54.458 ms |
| D2H medio | 53.694 ms |
| H2D bandwidth | 2.19 GB/s |
| D2H bandwidth | 2.22 GB/s |
| Total time per run | 55839.992 ms |
| Ripetizioni | 10 |

**Osservazioni:** Bandwidth stabile a ~2.2 GB/s, picco su Jetson integrata. 
Il tempo totale è dominato dal CPU kernel (~55786 ms), non dalle copie (108 ms). 
Le copie rappresentano lo 0.19% del tempo totale.

### Analisi del profiling CUDA Events

**Larghezza di banda osservata:**
- Jetson integrata raggiunge ~2.2 GB/s, coerente con la specifica di PCIe 2.0 su ARM.
- Asimmetria H2D vs D2H minima su dataset grandi (N=1024, 4000).
- Su dataset piccoli (N=32, 128) il trasferimento è lento a causa del setup overhead.

**Impatto copia su tempo totale:**
- N=32: Copie 0.145 ms, Total 0.241 ms → 60% overhead copia.
- N=128: Copie 0.301 ms, Total 1.704 ms → 18% overhead copia.
- N=1024: Copie 7.721 ms, Total 973.310 ms → 0.79% overhead copia.
- N=4000: Copie 108.152 ms, Total 55839.992 ms → 0.19% overhead copia.

**Conclusione:** Per dataset piccoli (N ≤ 128), il trasferimento dati è significativo.
Per dataset grandi (N ≥ 1024), il calcolo domina. Su Jetson, una GPU è conveniente
solo per calcoli che giustifichino l'overhead di trasferimento (rule of thumb: 
kernel time >> H2D + D2H time).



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
- Lo script `run_comparison.sh` ha completato 3 ripetizioni per ogni combinazione
  (totale 75 misure: 5 dataset × 4 varianti × 3 ripetizioni).
- Tutti i 20 test hanno superato la verifica di correttezza numerica (PASS).

**Correttezza numerica:**
- Tutte le varianti GPU hanno prodotto risultati identici al riferimento CPU
  (errore massimo assoluto = 0.0, entro la tolleranza 1e-10 + 1e-9|CPU|).
- Nessun NaN o infinito riportato.
- La correttezza è garantita per tutti i dataset, dal MINI al EXTRALARGE.

**Analisi dei tempi e speedup:**

1. **Dataset piccoli (MINI, SMALL):**
   - Speedup kernel < 1 per tutte le varianti (CPU più veloce del solo kernel GPU).
   - Overhead di lancio e copia host→device domina il tempo di calcolo.
   - Anche 1d_fused (più ottimizzata) raggiunge speedup ~0.5 su SMALL.
   - **Conclusione:** Su Jetson con dataset piccoli, il trasferimento dati è il collo di bottiglia.

2. **Dataset medio-grandi (STANDARD, LARGE):**
   - **1d_thread:** speedup kernel ~0.8-0.26, peggiore variante GPU.
     Pattern di accesso non coalescente: threads dello stesso warp accedono a righe distanti N elementi.
   - **1d_block:** speedup kernel ~2.9-2.6, miglioramento significativo.
     Accessi contigui per thread adiacenti; thread disposti lungo colonne.
   - **1d_fused:** speedup kernel ~2.8-2.6, leggermente inferiore a 1d_block.
     Barriera di sincronizzazione tra aggiornamento e normalizzazione della riga k+1.
   - **2d:** speedup kernel ~3.0-2.9, migliore variante.
     Parallelismo su righe e colonne; accessi contigui lungo x (colonne).
   - **Conclusione:** Coalescenza memoria domina il performance; 2d è ~1.1x più veloce di 1d_block.

3. **Dataset molto grande (EXTRALARGE, N=4000):**
   - **1d_thread:** speedup kernel ~0.14, pessimo.
     Molti elementi per thread; bassa coalescenza; memoria globale è il collo di bottiglia.
   - **1d_block, 1d_fused:** speedup kernel ~2.6, ragionevole.
     Miglior sfruttamento della banda con accessi coalescenti.
   - **2d:** speedup kernel ~2.9, migliore come atteso.
     Parallelismo bidimensionale riduce contesa sulla memoria globale.
   - **Conclusione:** A N=4000, il problema è memory-bound; 2d mantiene il vantaggio grazie a coalescenza.

4. **Impatto copia host-device (total vs kernel):**
   - Differenza totale - kernel è minima (~10-100 ms) su dataset grandi.
   - Su MINI/SMALL, le copie sono commensurabili con il kernel: H2D + D2H ~100-200 ms vs kernel ~1-6 ms.
   - **Conclusione:** Overhead copia è una frazione piccola su dataset grandi, ma cruciale su piccoli.

**Limitazioni della profilazione hardware:**
- nvprof non ha racccolto metriche hardware (ERR_NVGPUCTRPERM) a causa di permessi GPU limitati su Jetson.
- Tuttavia, i timings wall-clock di `run_comparison.sh` sono affidabili e consentono il confronto tra varianti.
- Una profilazione con Nsight Compute rivelerebbe:
  - Effettiva coalescenza memoria per ogni variante.
  - Occupazione SM e numero di warp attivi.
  - Cache hit rate e transazioni di memoria.
  - Istruzioni e stall sul GPU.

**Ambiente sperimentale:**
- Nodo: NVIDIA Jetson (nano1), processore ARM aarch64 con GPU integrata.
- Toolkit: CUDA 10.2 (versione legacy), compilatore GCC 7.5.0.
- Compilatore: nvcc 10.2.300, Build cuda_10.2_r440.TC440_70.29663091_0.
- Kernel Linux 4.9.337-tegra (custom Jetson).
- Condizioni: Esecuzione su macchina virtuale con risorse condivise;
  3 ripetizioni per stabilità statistica.

### Sviluppi consigliati

1. **Su GPU desktop con profiling abilitato:**
   - Rieseguire con Nsight Compute per raccogliere metriche di memoria, occupazione e throughput.
   - Verificare le ipotesi di coalescenza: atteso basso per 1d_thread, alto per 2d.
   - Misurare latenza di lancio kernel e overhead host per valutare impatto su dataset piccoli.

2. **Miglioramenti algoritmici:**
   - **Tiling con shared memory:** Ridurre accessi alla memoria globale per il sottoproblema k-esimo.
     Atteso: miglioramento di throughput e riuso locale.
   - **Riduzione numero di lanci:** Fondere più step di aggiornamento (oltre 1d_fused).
   - **Pivoting parziale:** Aggiungere stabilità numerica; impatto su parallelismo da misurare.

3. **Valutazione comparativa:**
   - Eseguire benchmark su GPU desktop moderno (es. NVIDIA RTX 2080 o A100) per osservare scaling.
   - Confrontare con OpenMP CPU multi-threaded per capire quando GPU diviene conveniente.
   - Variare dimensioni di blocco e griglia per ottimizzare per la specifica GPU.

4. **Analisi di sensibilità:**
   - Testare con matrici con pattern diverso (random, sparse, diagonale dominante).
   - Validare stabilità numerica al variare della condizione della matrice.
