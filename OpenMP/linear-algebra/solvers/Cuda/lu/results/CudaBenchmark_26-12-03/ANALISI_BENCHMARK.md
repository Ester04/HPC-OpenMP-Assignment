# Analisi benchmark CUDA LU — CudaBenchmark_26-12-03

## Ambiente e metodo

- **GPU di test:** NVIDIA Jetson Nano (`nano1`), Linux aarch64, kernel 4.9.337.
- **CUDA / profiler:** CUDA Toolkit e `nvprof` 10.2.300; profiling eseguito tramite `sudo`.
- **Configurazione:** 5 ripetizioni per configurazione; tile 2D `16x16`, `32x8`, `32x16`, `32x32`, `64x16`.
- **Dataset:** MINI (N=32), SMALL (N=128), STANDARD (N=1024), LARGE (N=2000), EXTRALARGE (N=4000).

I tempi R1–R5 e le mediane riportano la somma delle attività GPU dei kernel di aggiornamento e normalizzazione, in millisecondi. Le copie H2D e D2H sono riportate separatamente e non sono incluse nel tempo dei kernel. Le colonne delle componenti mostrano le mediane, calcolate separatamente sulle ripetizioni valide; per questo la loro somma può differire leggermente dalla mediana del totale.

`Update / normalize` indica il numero di invocazioni dei kernel corrispondenti. Per `1d_fused`, `update` è il kernel `update_and_normalize`, mentre l'unica invocazione di `normalize_row` è quella iniziale. `NAxNA` indica che la variante 1D non usa una tile 2D configurabile.

Sono presenti **189 profili validi su 200 attesi**. Due configurazioni 2D EXTRALARGE non compaiono nei risultati; una quarta configurazione EXTRALARGE ha quattro profili validi su cinque. Questi dati mancanti sono indicati con `—` e non sono conteggiati come zero.

## MINI — N=32

| Variante / blocco | Tempi kernel R1–R5 (ms) | Mediana kernel (ms) | Update med. (ms) | Normalizza med. (ms) | H2D / D2H med. (ms) | Chiamate update / normalize |
|---|---|---:|---:|---:|---:|---:|
| 1d_thread / NAxNA | 0.221905, 0.222486, 0.222894, 0.222528, 0.221956 | 0.222486 | 0.172465 | 0.049912 | 0.001876 / 0.001562 | 31 / 31 |
| 1d_block / NAxNA | 0.131092, 0.131402, 0.131193, 0.130566, 0.130410 | 0.131092 | 0.081281 | 0.049811 | 0.001667 / 0.001511 | 31 / 31 |
| 1d_fused / NAxNA | 0.094618, 0.094882, 0.095034, 0.095031, 0.094980 | 0.094980 | 0.090811 | 0.004116 | 0.001719 / 0.001511 | 31 / 1 |
| 2d / 16x16 | 0.093056, 0.093205, 0.093312, 0.093579, 0.093680 | 0.093312 | 0.043609 | 0.049703 | 0.001876 / 0.001512 | 31 / 31 |
| 2d / 32x8 | 0.093524, 0.093102, 0.093688, 0.093408, 0.093835 | 0.093524 | 0.043661 | 0.049759 | 0.001616 / 0.001511 | 31 / 31 |
| 2d / 32x16 | 0.094940, 0.095295, 0.095205, 0.096136, 0.095293 | 0.095293 | 0.045535 | 0.049707 | 0.001616 / 0.001563 | 31 / 31 |
| 2d / 32x32 | 0.099667, 0.099360, 0.099195, 0.099513, 0.099820 | 0.099513 | 0.049755 | 0.049910 | 0.001668 / 0.001512 | 31 / 31 |
| 2d / 64x16 | 0.101656, 0.101493, 0.101860, 0.101647, 0.101600 | 0.101647 | 0.051740 | 0.049857 | 0.001875 / 0.001512 | 31 / 31 |

**Considerazioni.** La tile `16x16` è la più veloce (0.093312 ms), ma `32x8` e `1d_fused` sono molto vicine: le differenze sono inferiori a 0.002 ms. Con N così piccolo i tempi sono brevi e le differenze tra le configurazioni 2D migliori sono ridotte. Le tile più grandi (`32x32` e `64x16`) sono più lente.

## SMALL — N=128

| Variante / blocco | Tempi kernel R1–R5 (ms) | Mediana kernel (ms) | Update med. (ms) | Normalizza med. (ms) | H2D / D2H med. (ms) | Chiamate update / normalize |
|---|---|---:|---:|---:|---:|---:|
| 1d_thread / NAxNA | 3.119963, 3.119915, 3.121005, 3.121214, 3.121754 | 3.121005 | 2.923119 | 0.197886 | 0.013963 / 0.011099 | 127 / 127 |
| 1d_block / NAxNA | 1.244025, 1.243359, 1.243052, 1.243640, 1.245592 | 1.243640 | 1.046551 | 0.197300 | 0.013910 / 0.011097 | 127 / 127 |
| 1d_fused / NAxNA | 1.078753, 1.083252, 1.079092, 1.078877, 1.080540 | 1.079092 | 1.074873 | 0.004272 | 0.013911 / 0.011254 | 127 / 1 |
| 2d / 16x16 | 0.872679, 0.871616, 0.873550, 0.873409, 0.873555 | 0.873409 | 0.675787 | 0.197055 | 0.014120 / 0.010993 | 127 / 127 |
| 2d / 32x8 | 0.885506, 0.886313, 0.886852, 0.885540, 0.885630 | 0.885630 | 0.688531 | 0.197246 | 0.013963 / 0.011046 | 127 / 127 |
| 2d / 32x16 | 0.926118, 0.927375, 0.924945, 0.925215, 0.927377 | 0.926118 | 0.728958 | 0.197160 | 0.013963 / 0.011046 | 127 / 127 |
| 2d / 32x32 | 1.067781, 1.067887, 1.068668, 1.068765, 1.068463 | 1.068463 | 0.870846 | 0.197153 | 0.013912 / 0.010994 | 127 / 127 |
| 2d / 64x16 | 1.086965, 1.086234, 1.085893, 1.086789, 1.084827 | 1.086234 | 0.890016 | 0.196167 | 0.013442 / 0.011045 | 127 / 127 |

**Considerazioni.** `2d 16x16` è la configurazione migliore (0.873409 ms), circa il 19% più veloce di `1d_fused`. `2d 32x8` è seconda e dista circa l'1.4% dalla prima. Anche qui le tile 2D più grandi non danno vantaggi.

## STANDARD — N=1024

| Variante / blocco | Tempi kernel R1–R5 (ms) | Mediana kernel (ms) | Update med. (ms) | Normalizza med. (ms) | H2D / D2H med. (ms) | Chiamate update / normalize |
|---|---|---:|---:|---:|---:|---:|
| 1d_thread / NAxNA | 1216.481312, 1216.346428, 1220.188604, 1215.223021, 1216.349584 | 1216.349584 | 1213.393266 | 3.024217 | 3.305891 / 4.163733 | 1023 / 1023 |
| 1d_block / NAxNA | 343.723405, 342.939372, 342.059297, 342.592386, 342.334416 | 342.592386 | 339.537634 | 3.054752 | 3.125458 / 4.090517 | 1023 / 1023 |
| 1d_fused / NAxNA | 354.717650, 352.053349, 354.885166, 351.841399, 352.900088 | 352.900088 | 352.891493 | 0.008439 | 3.124705 / 4.057536 | 1023 / 1 |
| 2d / 16x16 | 360.518101, 362.499422, 361.578091, 363.956005, 361.738974 | 361.738974 | 358.712199 | 3.029900 | 3.142530 / 4.074614 | 1023 / 1023 |
| 2d / 32x8 | 341.423430, 339.576285, 340.445420, 339.815130, 339.939296 | 339.939296 | 336.886545 | 3.045576 | 3.149507 / 4.096679 | 1023 / 1023 |
| 2d / 32x16 | 396.440789, 396.132152, 395.532145, 395.469298, 396.270309 | 396.132152 | 393.178038 | 3.049464 | 3.200054 / 4.112292 | 1023 / 1023 |
| 2d / 32x32 | 464.073766, 465.991348, 464.971000, 465.794251, 464.169339 | 464.971000 | 461.923783 | 3.047217 | 3.176832 / 4.118871 | 1023 / 1023 |
| 2d / 64x16 | 439.130948, 438.062445, 438.273463, 438.417269, 439.392749 | 438.417269 | 435.362765 | 3.054504 | 3.156537 / 4.098190 | 1023 / 1023 |

**Considerazioni.** La tile `32x8` è la più veloce (339.939 ms), ma `1d_block` è vicina (342.592 ms, circa lo 0.8% più lenta). `1d_thread` richiede circa 3.6 volte il tempo della configurazione migliore. `32x32` e `64x16` risultano sensibilmente più lente di `32x8`.

## LARGE — N=2000

| Variante / blocco | Tempi kernel R1–R5 (ms) | Mediana kernel (ms) | Update med. (ms) | Normalizza med. (ms) | H2D / D2H med. (ms) | Chiamate update / normalize |
|---|---|---:|---:|---:|---:|---:|
| 1d_thread / NAxNA | 29515.096478, 28588.925755, 27985.750210, 28049.651949, 30214.972221 | 28588.925755 | 28581.081713 | 7.926831 | 13.646296 / 14.149376 | 1999 / 1999 |
| 1d_block / NAxNA | 2636.290655, 2639.072787, 2635.107282, 2634.718134, 2638.273149 | 2636.290655 | 2628.329790 | 7.977092 | 13.279632 / 14.259643 | 1999 / 1999 |
| 1d_fused / NAxNA | 2644.498870, 2642.915280, 2641.156072, 2647.011177, 2644.443036 | 2644.443036 | 2644.428608 | 0.014428 | 13.228320 / 14.101855 | 1999 / 1 |
| 2d / 16x16 | 2786.015145, 2799.104540, 2790.248662, 2796.344451, 2785.341105 | 2790.248662 | 2782.231949 | 7.941958 | 13.224284 / 14.453887 | 1999 / 1999 |
| 2d / 32x8 | 2599.961333, 2590.373303, 2592.481699, 2586.269920, 2597.246442 | 2592.481699 | 2584.523466 | 7.958233 | 13.263440 / 14.176821 | 1999 / 1999 |
| 2d / 32x16 | 3069.896103, 3079.120262, 3077.155242, 3087.691077, 3072.488190 | 3077.155242 | 3069.048574 | 8.041884 | 13.161073 / 14.207014 | 1999 / 1999 |
| 2d / 32x32 | 3551.214166, 3557.035750, 3547.464497, 3547.250228, 3551.745511 | 3551.214166 | 3543.149892 | 8.052071 | 13.148558 / 14.144497 | 1999 / 1999 |
| 2d / 64x16 | 3359.332089, 3359.568744, 3357.314224, 3360.030000, 3364.367778 | 3359.568744 | 3351.517607 | 7.944137 | 13.299168 / 14.125680 | 1999 / 1999 |

**Considerazioni.** `2d 32x8` è la più veloce (2592.482 ms), circa l'1.7% più rapida di `1d_block`. `1d_thread` è oltre 11 volte più lento della migliore configurazione e mostra anche una variabilità tra ripetizioni superiore alle altre varianti. `32x32` e `64x16` non migliorano il risultato.

## EXTRALARGE — N=4000

| Variante / blocco | Tempi kernel R1–R5 (ms) | Mediana kernel (ms) | Update med. (ms) | Normalizza med. (ms) | H2D / D2H med. (ms) | Chiamate update / normalize |
|---|---|---:|---:|---:|---:|---:|
| 1d_thread / NAxNA | 432099.383389, 431787.133860, 432954.125465, 432925.749431, 433420.832330 | 432925.749431 | 432900.974902 | 24.783497 | 54.085167 / 54.426931 | 3999 / 3999 |
| 1d_block / NAxNA | 22692.100733, 22733.816648, 22701.675997, 22726.185210, 22708.738488 | 22708.738488 | 22684.438908 | 24.356987 | 54.179358 / 54.332639 | 3999 / 3999 |
| 1d_fused / NAxNA | 22706.107998, 22699.337557, 22716.210690, 22694.759723, 22722.539386 | 22706.107998 | 22706.083466 | 0.024532 | 54.125342 / 54.306858 | 3999 / 1 |
| 2d / 16x16 | 22917.727769, 22960.303964, 22967.967907, 22914.388015, 22899.551909 | 22917.727769 | 22893.142547 | 24.571695 | 53.938147 / 54.394888 | 3999 / 3999 |
| 2d / 32x8 | 21292.138482, 21273.415420, 21255.823969, 21246.143448, 21338.434928 | 21273.415420 | 21248.840528 | 24.574892 | 54.069591 / 54.409685 | 3999 / 3999 |
| 2d / 32x16 | 25305.428053, 25253.441411, 25287.600471, 25421.852260, — | 25296.514262 | 25271.906265 | 24.517171 | 53.996478 / 54.327111 | 3999 / 3999 |
| 2d / 32x32 | — | — | — | — | — / — | — |
| 2d / 64x16 | — | — | — | — | — / — | — |

**Considerazioni.** Tra i dati disponibili, `2d 32x8` è la migliore (21273.415 ms), circa il 6.7% più veloce di `1d_fused`. `1d_thread` richiede circa 20 volte il tempo della migliore configurazione. Il confronto delle tile 2D è incompleto: `32x32` e `64x16` non sono presenti e `32x16` ha solo quattro ripetizioni valide; non è quindi possibile trarre una conclusione definitiva sull'intera sweep per N=4000.

## Confronto sintetico

| Dataset | Migliore configurazione misurata | Mediana kernel (ms) | Migliore 1D | Mediana 1D (ms) | Speedup vs 1d_thread |
|---|---|---:|---|---:|---:|
| MINI (32) | 2d / 16x16 | 0.093312 | 1d_fused | 0.094980 | 2.38x |
| SMALL (128) | 2d / 16x16 | 0.873409 | 1d_fused | 1.079092 | 3.57x |
| STANDARD (1024) | 2d / 32x8 | 339.939296 | 1d_block | 342.592386 | 3.58x |
| LARGE (2000) | 2d / 32x8 | 2592.481699 | 1d_block | 2636.290655 | 11.03x |
| EXTRALARGE (4000) | 2d / 32x8* | 21273.415420 | 1d_fused | 22706.107998 | 20.35x |

\* Migliore tra le configurazioni EXTRALARGE effettivamente misurate.

**Considerazioni.** Le tile `16x16` sono competitive sui dataset piccoli, mentre `32x8` è la migliore configurazione misurata a partire da N=1024. La variante `1d_thread` degrada nettamente al crescere della matrice. La variante `1d_fused` riduce le chiamate di normalizzazione da N−1 a una, ma il tempo delle sole attività GPU non mostra un vantaggio netto rispetto a `1d_block` sui dataset grandi: per quantificare il beneficio della riduzione dei lanci serve misurare anche il tempo end-to-end.

## Conclusioni e prossimi test

1. **Completare i dati EXTRALARGE.** Eseguire cinque ripetizioni valide di `2d 32x16` e tutte le cinque ripetizioni di `2d 32x32` e `2d 64x16`. Il confronto delle tile a N=4000 è al momento parziale.
2. **Misurare il tempo end-to-end.** Aggiungere una misura che includa l'overhead CPU e i lanci dei kernel, ad esempio un timer host attorno all'intero calcolo e, separatamente, CUDA events per le regioni GPU. Il tempo delle attività riportato da `nvprof` da solo non quantifica tutto il costo dei lanci.
3. **Verificare la correttezza numerica.** Eseguire il confronto con una soluzione CPU per ciascuna variante e dimensione; il profilo temporale non certifica che il risultato sia corretto.
4. **Trovare la causa delle differenze tra tile.** Raccogliere, se supportato dall'ambiente, occupancy per SM, registri per thread, memoria condivisa e throughput/banda di memoria. I tempi osservati non dimostrano da soli che le tile più grandi siano penalizzate dall'occupancy.
5. **Ampliare il tuning 1D.** Provare più valori di thread per blocco, inclusi 128, 256, 512 e 1024 quando validi per il dispositivo, soprattutto per `1d_block` e `1d_fused`.
6. **Controllare la stabilità del benchmark.** Aumentare le ripetizioni, alternare l'ordine delle configurazioni e registrare frequenza, temperatura e potenza della GPU; riportare mediana e dispersione, non solo il valore migliore.
7. **Valutare il costo dei trasferimenti.** Per le matrici grandi le copie sono piccole rispetto al tempo dei kernel; per N piccoli il loro peso relativo cresce. Misurare separatamente il tempo totale includendo trasferimenti aiuta a valutare scenari d'uso reali.

Le metriche di occupancy e di banda non sono incluse nei file analizzati. Inoltre, il warning di `nvprof` relativo al profiling della Unified Memory non indica di per sé un errore nei kernel: i report considerati contengono attività GPU valide.
