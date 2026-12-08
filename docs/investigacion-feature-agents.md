# Medir antes de generar: el estado del arte en feature engineering automatizado y qué hacer con la mora hipotecaria

Fecha del informe: 2026-10-23. Todas las fuentes web fueron consultadas por los investigadores A–I el 2026-10-23, salvo que se indique otra fecha. Convenciones: **Evidencia** es lo que dice una fuente citada; **Propuesta propia** o **Inferencia** es razonamiento del autor del informe, no resultado publicado; **[NO VERIFICADO]** marca lo que no se pudo confirmar en fuente primaria. Donde una nota A–H contradice una verificación I1–I3, manda la verificación (ver Anexo A).

---

## 1. Resumen ejecutivo y recomendación para nuestro caso

**Respuesta corta.** No conviene invertir en AutoFE como vía para llegar a Gini 0,72 (generación masiva de transformaciones con OpenFE, CAAFE, LLM-FE o similares). Sí conviene invertir primero en el arnés de medición y memoria, y después en candidatas con información nueva, no en más transformaciones de las mismas columnas.

1. **El problema de partida es de medición, no de generación.** El efecto de las 13 variables manuales (+0,004 Gini) es 4 veces menor que el ruido por semilla (±0,016). Con 5 semillas, el efecto mínimo detectable es de unos 0,020 Gini si la diferencia pareada tiene la misma desviación que la línea base (cálculo propio, tabla 1.1). Un agente que "mide con semillas pareadas" solo sirve si antes se mide cuánto ruido tiene la diferencia pareada.
2. **La brecha a la meta es grande.** Pasar de 0,694 a 0,72 son +0,026 Gini (≈ +0,013 AUC), unas 6,5 veces lo que dieron las 13 variables manuales (cálculo propio, Gini = 2·AUC − 1).
3. **La evidencia de AutoFE no cubre nuestra escala.** Ningún método LLM-FE publicado se evaluó con split temporal, desbalance de ~2 % ni decenas de millones de filas; todos usan splits aleatorios ([LLM-FE v3](https://arxiv.org/html/2503.14434), 2026-10-23; auditoría de repos H). OpenFE solo corrió con datasets de hasta ~36 000 filas y falló en 22 de 51 en el benchmark de TabPrep ([TabPrep](https://arxiv.org/html/2606.02384), 2026-10-23). Tampoco hay replicación independiente contra un GBDT afinado ([LATTEArena](https://arxiv.org/abs/2606.09004) sería el candidato a leer entero; solo se leyó el resumen).
4. **Qué atacar primero (orden propuesto):** (a) calibrar el ruido con una prueba A/A (modelo base contra modelo base con una variable placebo) para obtener σ_d y el efecto mínimo detectable; (b) auditar etiqueta, validación y tuning de XGBoost (horizonte, censura por prepago, efecto de las moratorias de 2020-2021, columnas como `meses_seguimiento`); (c) probar pocas familias de variables con información nueva y sustento en la literatura hipotecaria (LTV actualizado con HPI regional, desempleo estatal rezagado, incentivo de refinanciar, burnout); (d) recién entonces dejar que el LLM proponga variantes dentro de esas familias.
5. **Potencia (cálculo propio):** para detectar +0,004 con α = 0,05 y 80 % de potencia hacen falta ≈ 126 réplicas pareadas si σ_d = 0,016, ≈ 251 si las réplicas no están pareadas (σ_d = 0,0226), y solo ≈ 8 si el pareo es casi perfecto (σ_d = 0,004). Con corrección de Bonferroni para 300 candidatas las cifras se multiplican por ≈ 2,7. Por eso se propone probar familias (pocas hipótesis) y un esquema de dos etapas.
6. **Guarda y memoria.** La guarda actual (rechazar `lead()`/`FOLLOWING`) es sintáctica; falta declarar la disponibilidad del dato y una prueba ejecutable con corte T desplazado, que ninguna herramienta revisada empaqueta. La base de conocimiento está respaldada en agentes de código, web y juegos (DS-Agent, AWM, Voyager), no en variables SQL de mora: hay que medirla con un A/B.
7. **Kaggle:** los Términos (22-jun-2025) prohíben rastrear/copiar a escala y no fijan "Apache 2.0 por defecto"; indexar solo ideas reformuladas con URL y licencia.

### 1.1 Cálculo de potencia y número de réplicas (cálculo propio, no de una fuente)

Fórmula de aproximación normal: n ≈ (z₁₋α/2 + z_potencia)² · (σ_d/δ)², con δ = 0,004 Gini, potencia 80 % (z = 0,842) y σ = 0,016 interpretada como desviación estándar del Gini por semilla (supuesto a confirmar; si ±0,016 fuera un rango o un intervalo, σ sería menor y las cifras bajarían). La desviación de la diferencia pareada es σ_d = σ·√(2(1 − ρ)), donde ρ es la correlación entre el Gini con y sin la variable al variar la semilla. La t de Student exige algo más de réplicas que la normal cuando n es pequeño.

| ρ (pareo) | σ_d | n, una prueba (α = 0,05) | n, Bonferroni m = 10 | n, Bonferroni m = 300 | Efecto mínimo con 5 semillas |
|---|---|---|---|---|---|
| 0 (sin pareo) | 0,0226 | ≈ 251 | ≈ 426 | ≈ 679 | ≈ 0,028 |
| 0,50 | 0,016 | ≈ 126 | ≈ 213 | ≈ 340 | ≈ 0,020 |
| 0,75 | 0,0113 | ≈ 63 | ≈ 107 | ≈ 170 | ≈ 0,014 |
| 0,875 | 0,008 | ≈ 31 | ≈ 53 | ≈ 85 | ≈ 0,010 |
| 0,969 | 0,004 | ≈ 8 | ≈ 13 | ≈ 21 | ≈ 0,005 |

Lectura: con 5 semillas solo se resuelve +0,004 si el pareo es casi perfecto (ρ ≈ 0,97). La nota D calculó 126 réplicas con σ_d = 0,016 (coincide con la fila ρ = 0,50) y estimó el factor de Bonferroni en ≈ 2,5 con z ≈ 3,6; recalculado con α/2m para m = 300 el valor crítico es z = 3,76 y el factor es ≈ 2,7 (Anexo B).

**Inferencia importante.** Un ruido de ±0,016 Gini por semilla es grande para XGBoost con millones de filas y datos fijos. Si en las 5 semillas también cambia el reparto de préstamos (split, submuestreo), la mayor parte del ±0,016 es varianza de datos, no de entrenamiento. En ese caso, fijar el split temporal y variar solo la semilla de entrenamiento daría un σ_d mucho menor, pero la conclusión quedaría condicionada a ese conjunto de prueba, y hay que añadir un bootstrap por préstamo para cuantificar la incertidumbre del conjunto de prueba. Las semillas miden solo aleatoriedad algorítmica, no variabilidad por datos ([D, nota de síntesis; scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html), 2026-10-23).

---

## 2. Tabla comparativa de métodos y agentes

Fuentes de licencia, actividad y estrellas: auditoría de repos H (GitHub API y clones, 2026-10-23), corregida por I1 e I2 donde corresponde. "NV" = [NO VERIFICADO]. Las cifras de rendimiento son de los autores salvo que se indique.

### 2.1 Agentes y métodos con LLM

| Método | Enfoque | Cómo evita la fuga | Costo | Escala (pandas/Spark) | Licencia y actividad (H/I1) | Evidencia | Fuente |
|---|---|---|---|---|---|---|---|
| **CAAFE** (NeurIPS 2023) | El LLM escribe código de variables a partir de la descripción del dataset; se conserva la variable si mejora en validación | No tiene mecanismo temporal; CV con `RepeatedKFold` semilla 0 y split aleatorio (H) | README: ≈ USD 0,50 (GPT-4) / 0,05 (GPT-3.5) para 1 000 filas, 10 columnas, 10 iteraciones (cifra histórica); 4 min 43 s por dataset, ~90 % en generar código; 7,4 % de variables defectuosas | pandas; no Spark. Falló en Bank (45 000 filas) y Ethereum (254 973) en la configuración con TabPFN | Apache 2.0 (archivo; la API devuelve `NOASSERTION`); repo canónico `noahho/CAAFE`, 203 estrellas, último commit 2024-12-20; PyPI 0.1.6 (2023-06-17) | AUC medio 0,798 a 0,822 **con TabPFN como clasificador** (11/14 mejoran); LR 0,754 a RF 0,782 en la misma tabla; con GPT-3.5 solo 6/14. Ningún GBDT afinado | [arXiv 2305.03403](https://arxiv.org/pdf/2305.03403); [repo](https://github.com/noahho/CAAFE); [PyPI](https://pypi.org/pypi/caafe/json); [FeRG-LLM](https://arxiv.org/pdf/2503.23371) |
| **FeatLLM** (ICML 2024) | El LLM propone reglas por clase; se convierten a variables binarias y un modelo lineal las usa; bagging | Ninguno; split aleatorio 80/20 | 30 consultas en entrenamiento, 0 en inferencia; sin USD | pandas; diseñado para few-shot (4-16 ejemplos); errores de parseo hasta 40 % en Credit-g | **Sin licencia** (404), 47 estrellas, último commit 2024-05-02 | AUC medio 77,86/79,31/80,70 (4/8/16 ejemplos) contra TabLLM 70,26/72,76/76,22 | [arXiv](https://arxiv.org/html/2404.09491v2); [repo](https://github.com/Sungwon-Han/FeatLLM) |
| **LLM-FE** (TMLR, con listado ICLR 2026) | Búsqueda evolutiva estilo FunSearch: el LLM propone programas de transformación; 3 "islas"; los mejores entran como ejemplos del siguiente prompt | Ninguno explícito; CV aleatoria de 5 folds, semilla 42 en el notebook (H) | 20 muestras LLM por método; sin USD (solo un gráfico de Pareto cualitativo) | pandas; sin Spark; datasets pequeños (19 de clasificación, 10 de regresión) | **MIT**, 93 estrellas, último commit 2026-05-10 | v3: rango medio 1,42 en clasificación (OpenFE 3,63; CAAFE 3,47) y 1,10 en regresión; **incluye Wilcoxon** con 25 pares por dataset; XGBoost 0,820 a 0,840 con GPT-3.5, ±0,020-0,022 (orden del ruido entre splits); adult 0,874 contra 0,873 | [arXiv v3](https://arxiv.org/html/2503.14434); [repo](https://github.com/nikhilsab/LLMFE) |
| **MLE-STAR** (Google, NeurIPS 2025) | Búsqueda web de modelos y refinamiento de un bloque de código a la vez, elegido por ablación; verificador de fuga, depuración y verificador de uso de datos | Verificador de **fuga de preprocesamiento** (train/test), no temporal. Sin él, en spaceship-titanic la validación subió de 0,8188 a 0,8677 y el test bajó de 0,8033 a 0,7343 | Costos (Apéndice F) NV; 24 h por tarea según el paper | Kaggle de tamaño pequeño-mediano | El repo de los autores (`jaehyun513/MLE-STAR`) tiene **solo ejemplos de salida**, sin código del agente ni licencia, 17 estrellas, commit 2025-08-26. La reimplementación `WalkingDevFlag/MLE-STAR-Open` dice MIT en el README pero no tiene archivo de licencia (`NOASSERTION`) | 63,6 % de medalla (36,4 % oro) en MLE-bench Lite con Gemini-2.5-Pro; 43,9 % con Flash contra AIDE 25,8 % | [arXiv v3](https://arxiv.org/html/2506.15692); [repo autores](https://github.com/jaehyun513/MLE-STAR); [MLE-STAR-Open](https://github.com/WalkingDevFlag/MLE-STAR-Open) |
| **AIDE** (Weco AI) | Búsqueda en árbol sobre scripts con operadores draft/debug/improve; el FE no es un módulo propio | Ninguna garantía genérica; los ejemplos usan splits aleatorios (H) | Weco-Kaggle con GPT-4 Turbo: mayoría bajo USD 1,50, máximo ≈ 2,50 | Python; Spark NV | **MIT**, 1 591 estrellas, commit 2026-10-16, release v0.2.2 (2025-11-05). El *journal* guarda nodos, código, salida y métrica y se resume en el prompt | Con o1-preview alcanza 16,9 % de medallas en MLE-bench (la mejor configuración publicada en el paper de MLE-bench) | [arXiv](https://arxiv.org/abs/2502.13138); [repo](https://github.com/WecoAI/aideml) |
| **AutoKaggle** | 5 agentes (lector, planificador, desarrollador, revisor, resumidor), 6 fases, biblioteca de funciones validadas | No verificado; ejemplos con `StratifiedKFold` aleatorio (H) | NV | Python; tabular Kaggle | Apache 2.0, 321 estrellas, commit 2024-12-04 | 0,85 de envíos válidos y 0,82 de puntaje integral en 8 competencias | [arXiv](https://arxiv.org/abs/2410.20424); [repo](https://github.com/multimodal-art-projection/AutoKaggle) |
| **DS-Agent** (ICML 2024) | Razonamiento basado en casos con un banco de casos de Kaggle | No verificado | USD 1,60 por ejecución en desarrollo y 0,13 en despliegue (GPT-4) | Python | **Sin licencia** (aunque el código es público); 245 estrellas, commit 2024-12-03 | 100 % de éxito en desarrollo con GPT-4 (éxito de ejecución, no mejora de métrica); +36 % de acierto al primer intento en despliegue con otros LLM | [arXiv](https://arxiv.org/abs/2402.17453); [repo](https://github.com/guosyjlu/DS-Agent) |
| **Data Interpreter / MetaGPT** | Grafo jerárquico de tareas; no es específico de FE | No hay contrato temporal (H) | Depende del proveedor | Python | MIT, 70 974 estrellas, commit 2026-01-21 | InfiAgent-DABench 75,9 % a 94,9 % | [arXiv](https://arxiv.org/pdf/2402.18679); [repo](https://github.com/FoundationAgents/MetaGPT) |
| **MARVIS-Agent** (riesgo de crédito) | Agente de modelado de riesgo con memoria acotada y auditable, muestras de desarrollo/validación/fuera de tiempo, KS/AUC/PSI | Declara partición fuera de tiempo (`modeling_split.py`), sin detalle as-of (H) | NV | Python + DuckDB SQL; Spark NV | MIT, 390 estrellas, commit 2026-10-12. Solo se revisó README y algunos módulos | Sin cifras de rendimiento verificadas | [repo](https://github.com/eddyzzl/marvis-risk-agent) |
| **Método LLM-FE 2025-2026** (REFeat, MALMAS, EFE, TOPOFE, SymboLLM-FE) | Variantes evolutivas, multiagente o con regresión simbólica | No discuten fuga en el resumen | NV | NV | Repos no verificados salvo MALMAS (`fxdong24/MALMAS`) | Solo se leyeron resúmenes, sin cifras; **no usar como magnitud** | [REFeat](https://arxiv.org/abs/2506.20357); [MALMAS](https://arxiv.org/abs/2604.20261); [EFE](https://arxiv.org/abs/2607.01548); [TOPOFE](https://arxiv.org/abs/2607.23286); [SymboLLM-FE](https://arxiv.org/abs/2608.28408) |
| **Marco LLM con control de fuga temporal** (MDPI *AI* 2026) | Clasifica variables en antecedentes, consecuentes y agregados históricos | Mecanismo propio de control de fuga | NV | Acciones de Tesla y fútbol (datasets pequeños) | NV | Autores y cifras NV (PDF ilegible); el único hallazgo directo sobre FE con LLM y fuga temporal, débil | [DOI 10.3390/ai7070245](https://doi.org/10.3390/ai7070245) |

### 2.2 Librerías clásicas, plataformas y modelos fundacionales

| Método | Enfoque | Cómo evita la fuga | Costo | Escala | Licencia y actividad | Evidencia | Fuente |
|---|---|---|---|---|---|---|---|
| **OpenFE** (ICML 2023) | Generación con 23 operadores, "feature boosting" para el aporte incremental y poda en dos etapas | Sin garantía temporal; holdout aleatorio 80/20 si el usuario no pasa índices (H) | Sobrecarga mediana de entrenamiento ≈ 19x | pandas. **Falló en 22 de 51 datasets y solo corrió hasta ~36 000 filas y 94 variables** (TabPrep); no probado a 11,4 M | MIT; commit 2024-05-27; 896 estrellas; PyPI 0.0.12 de 2023-05-25 con licencia vacía (el código vivo y el paquete están desfasados) | Supera al 99,3 % y 99,6 % de equipos en dos competencias de Kaggle (IEEE-CIS en el README); sin ganancia en OCTree (26,44 contra base 25,87) | [arXiv](https://arxiv.org/abs/2211.12507); [repo](https://github.com/IIIS-Li-Group/OpenFE); [PyPI](https://pypi.org/pypi/openfe/json); [TabPrep](https://arxiv.org/html/2606.02384) |
| **Featuretools (DFS)** | Apila primitivas de agregación y transformación sobre tablas relacionales | **`cutoff_time` por fila** (admite un DataFrame de cortes) y `time_index`; `training_window`; v1.25.0 retiró `Correlation`/`AutoCorrelation` por riesgo de fuga | Sin LLM | **Solo pandas desde v1.31.0 (2024-05-14)**: se eliminó el soporte de EntitySets desde Dask/PySpark | BSD-3; último release v1.31.0; último commit en `main` 2024-11-13 (el push de 2026-09-11 es de otras ramas); 7 688 estrellas | Tesis MIT: 3 competencias, en 2 superó a la mayoría y en 1 alcanzó el 94 % del mejor [NV, no se leyó el texto] | [Handling time](https://featuretools.alteryx.com/en/stable/getting_started/handling_time.html); [releases](https://github.com/alteryx/featuretools/releases); [PyPI](https://pypi.org/pypi/featuretools/json) |
| **tsfresh** | Cientos de estadísticos por serie; `roll_time_series` crea una ventana por punto | Rodado positivo solo usa valores hasta el timestamp de la ventana; el rodado negativo usa valores posteriores | Sin LLM | Bindings Dask y PySpark (`spark_feature_extraction_on_chunk`); documentación de Spark mínima; con 11,4 M de filas habría ~11,4 M de ventanas (inferencia) | MIT; v0.21.2 (2026-05-31); 9 479 estrellas | Sin cifra de mejora sobre GBDT | [Large data](https://tsfresh.readthedocs.io/en/latest/text/large_data.html); [Forecasting](https://tsfresh.readthedocs.io/en/latest/text/forecasting.html); [releases](https://github.com/blue-yonder/tsfresh/releases) |
| **AutoFeat** | Genera transformaciones no lineales y selecciona un subconjunto para modelos lineales | Sin cutoff; hay que separar train y test a mano | Sobrecarga ≈ 180x | pandas; falló en 33 de 51 datasets, hasta ~22 000 filas | MIT; PyPI 2.1.3 (2024-07-04); README: "intended for research purposes" | Paper de taller (ECML PKDD 2019) | [repo](https://github.com/cod3licious/autofeat); [arXiv 1901.07329](https://arxiv.org/abs/1901.07329) |
| **Feature-engine** | Transformadores tipo scikit-learn, incluye lags y ventanas (`shift`, rolling) | El usuario debe separar el tiempo | Sin LLM | pandas | BSD-3; PyPI 1.9.4 (2026-02-27); release de GitHub 2026-07-21 | n/a | [PyPI](https://pypi.org/pypi/feature-engine/json) |
| **AutoGluon-Tabular** | Generador de preprocesamiento (tipos, fechas, texto); no crea agregados ni interacciones | `validation_structure` por grupo o tiempo; `temporal_forward_only` | n/a | Una sola máquina; `use_bag_holdout="auto"` con ≥ 1 M de filas | Apache 2.0; 1.6.3 (2026-09-18) | Útil como ensamble/modelo, no como generador de variables de panel | [FE](https://auto.gluon.ai/stable/tutorials/tabular/tabular-feature-engineering.html); [fit](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html) |
| **H2O Driverless AI** | FE evolutiva: lags, agregados, target encoding, WoE | Brecha (gap) entre entrenamiento y prueba, horizonte y columnas no disponibles al predecir | Comercial | NV | Producto comercial; licencia NV | Sin evidencia pública de mejora sobre GBDT | [FE](https://docs.h2o.ai/driverless-ai/1-10-lts/docs/userguide/feature-engineering.html); [series](https://docs.h2o.ai/driverless-ai/1-10-lts/docs/userguide/time-series.html) |
| **Databricks AutoML** | Entrena varios modelos (incluye XGBoost y LightGBM) con preparación básica | Permite elegir columna de tiempo para dividir cronológicamente; avisos de calidad "no exhaustivos" | n/a | Desde Runtime 18.0 ML ya no viene integrado | `databricks-automl-runtime` 0.2.21 (2024-02-21) | Sin generación de lags/ventanas documentada | [docs](https://docs.databricks.com/aws/en/machine-learning/automl/) |
| **TabPrep** (preprint, 2026-06-01) | Línea base de expansión de variables para varias familias de modelos | Solo tareas IID | ≈ 6x de tiempo de entrenamiento (LightGBM) | pandas; **no está en PyPI**; instalación desde fuente con TabArena y AutoGluon | Apache 2.0; 24 estrellas; commit 2026-06-07 | Supera al mejor modelo previo de TabArena en 24/51 datasets (19 si se incluyen TabPFN-2.6 y TabICLv2); hay datasets sin beneficio; solo un preprint | [arXiv](https://arxiv.org/abs/2606.02384); [repo](https://github.com/atschalz/tabprep) |
| **TabPFN / TabICL** | Modelos fundacionales tabulares | n/a | Pesos de TabPFN-2.5/2.6/3/3.5 con licencia no comercial | Hasta 1 M de filas (TabPFN-3.5); TabICL escala a ~500 K con descarga a CPU/disco | Código TabPFN Apache 2.0; TabICL BSD-3 | Fuera de rango con 11,4 M de filas sin submuestreo | [TabPFN](https://github.com/PriorLabs/TabPFN); [TabICL](https://github.com/soda-inria/tabicl) |
| **Databricks Feature Engineering (UC)** | Feature tables con `timeseries_columns` y `FeatureLookup(timestamp_lookup_key)`; Feature Views con ventanas declarativas | Join point-in-time; ventana rolling [T−d, T) con final exclusivo; `delay` y `SourceLateness.settling_delay` | Materialización con pipelines serverless de Lakeflow, facturación "a costo" | Spark nativo | **Feature tables: GA. Feature Views: Public Preview** desde `databricks-feature-engineering` 0.16.0 (requiere DBR 17.0 ML+ o serverless) | Documentación oficial; sin evidencia de que reduzca la tasa de fuga frente a SQL versionado con guarda | [time-series](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/time-series); [API Feature Views](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/feature-views-api-reference); [notas de versión](https://docs.databricks.com/aws/en/release-notes/feature-store/databricks-feature-store) |
| **Feast** | Store open source con joins point-in-time | `event_timestamp <= timestamp de la entidad`; TTL; `created_timestamp` opcional | Sin LLM | Offline stores Spark y Dask | Apache 2.0; v0.67.0 (2026-10-13); 7 343 estrellas | Prueba retrieval point-in-time, no la validez de transformaciones previas | [docs](https://docs.feast.dev/getting-started/concepts/point-in-time-joins); [repo](https://github.com/feast-dev/feast) |

**Lectura de conjunto.** El patrón común de los métodos LLM es "generar código, puntuar en validación, conservar si mejora", con pocos candidatos, validación aleatoria y baselines débiles. Los LLM además tienden a producir variables demasiado simples (sumas de dos columnas) y rara vez agregaciones agrupadas, según el estudio de Küken, Purucker y Hutter con 4 LLM y 27 datasets ([arXiv 2410.17787](https://arxiv.org/abs/2410.17787), solo resumen leído). Para un panel préstamo-mes, la ganancia está en agregaciones temporales por préstamo; eso es justo lo que ese sesgo evita. En usabilidad, un estudio de 53 métodos AutoFE halló que en general son difíciles de usar, sin documentación y sin comunidad activa, y que ninguno permite fijar límites de tiempo y memoria ([arXiv 2508.13932](https://arxiv.org/abs/2508.13932)).

---

## 3. Qué adoptar ya, qué probar después y qué descartar

### 3.1 Adoptar ya

1. **Prueba A/A y protocolo de medición pareado.** Razón: sin conocer σ_d no se sabe si el sistema puede ver +0,004. El ejemplo de scikit-learn muestra cómo un t-test pareado ingenuo sobre remuestreos dio t = 2,611 y p = 0,005 cuando el corregido de Nadeau-Bengio dio t = 0,750 y p = 0,227 ([scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html), 2026-10-23). **Propuesta propia:** reportar delta por semilla con split fijo, más bootstrap por préstamo (IC95 de la diferencia, que ya prevé `decisions.md` §2), y tratar las variables bajo el efecto mínimo detectable como "inconclusas", no "rechazadas".
2. **Guarda estática ampliada y prueba de corte T desplazado.** Razón: la guarda actual cubre lo sintáctico; nadie cubre la disponibilidad. Featuretools y Databricks modelan esa idea (`cutoff_time`/`time_index`, `timeseries_columns`, `settling_delay`) ([Featuretools](https://featuretools.alteryx.com/en/stable/getting_started/handling_time.html); [Databricks](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/feature-views-api-reference)). El ejemplo de MLE-STAR sin verificador (validación 0,8677, test 0,7343) ilustra el riesgo de que un agente optimice una métrica y gane fuga ([arXiv](https://arxiv.org/html/2506.15692)).
3. **Control de comparaciones múltiples por etapas.** Razón: el máximo de ~300 deltas ruidosos con σ = 0,016 será positivo y grande por azar (maldición del ganador, inferencia de D). Holm o Benjamini-Hochberg para lotes; LORD/SAFFRON para el flujo continuo ([Javanmard y Montanari](https://arxiv.org/abs/1502.06197); [SAFFRON](https://arxiv.org/abs/1802.09098)).
4. **Holdout intocado y con presupuesto.** Razón: reutilizar el mismo holdout para decisiones adaptativas lo sobreajusta ([Dwork et al., Thresholdout](https://arxiv.org/abs/1506.02629); [Ladder](https://arxiv.org/abs/1502.04585)).
5. **Tarjeta de conocimiento y registro de fracasos desde el día 1** (sección 4). Razón: es barata y es el entregable que crece con cada prueba.
6. **Candidatas con información nueva, pocas y por familia.** Razón: la literatura hipotecaria sugiere que la ganancia viene de información que el GBDT no puede reconstruir desde columnas estáticas (LTV actualizado, macro regional, incentivo de refinanciar, burnout), no de combinar las mismas columnas. Detalle y cautelas en 3.4.
7. **Tuning y ensamblado del XGBoost antes de AutoFE.** Razón: TabArena y McElfresh et al. muestran que validación, ensamblado y tuning pesan tanto o más que la familia de modelo ([TabArena](https://arxiv.org/abs/2506.16791); [McElfresh](https://arxiv.org/abs/2305.02997)). No se sabe qué tanto se afinó el XGBoost actual [NO VERIFICADO].

### 3.2 Probar después

- **Arquitectura de LLM-FE como patrón (no su código tal cual).** Razón: es la más cercana a lo que se quiere (propuesta, validación, selección con memoria evolutiva en islas) y tiene licencia MIT, pero sus splits son aleatorios y trabaja en pandas con datasets pequeños. Adaptarla exige añadir guarda de fuga y semillas pareadas.
- **Patrón de MLE-STAR: refinamiento de un bloque a la vez por ablación y verificador de fuga como agente.** Razón: encaja con "medir aporte marginal" y con una guarda; el repo de los autores no es adoptable (solo ejemplos, sin licencia), así que se reimplementa el patrón.
- **OpenFE sobre una submuestra de préstamos completos**, solo como generador de candidatas. Razón: MIT y operadores útiles, pero la evidencia llega a ~36 000 filas, el holdout por defecto es aleatorio (mezclaría meses del mismo préstamo entre folds) y que exporte expresiones como SQL es [NO VERIFICADO]. Obligatorio pasar índices propios por préstamo y por tiempo.
- **DFS de Featuretools y tsfresh sobre una muestra**, como línea base C de `decisions.md` y para descubrir qué agregados importan, reescribiendo después los ganadores como SQL con ventanas. Razón: Featuretools tiene el mejor control temporal documentado (`cutoff_time` por fila) pero solo pandas; tsfresh tiene bindings PySpark con documentación mínima y su costo sería enorme a escala completa (inferencia).
- **Modelo auxiliar de prepago/hazard (DeepHit, bosques de supervivencia) como fuente de una variable.** Razón: Blumenstock et al. (2022) reportan mejor exactitud que Cox y Fine-Gray en hipotecas de EE. UU., pero solo se leyó el resumen indexado (texto completo tras paywall) ([RePEc](https://ideas.repec.org/a/taf/tjorxx/v73y2022i1p26-38.html)). Un préstamo que prepaga sale del riesgo, y eso afecta la etiqueta (inferencia).
- **Feature table en Unity Catalog con `timeseries_columns`** para registrar las variables aceptadas. Razón: da join as-of, linaje y gobierno en el camino GA; no hace falta almacén online. Valor marginal moderado para un equipo en batch (nota E). Verificar empíricamente la inclusividad del límite ("latest value before" contra "not later than" son ambiguos en la documentación) ([MS Learn](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/time-series)).
- **Leer LATTEArena completo.** Razón: 15 métodos, 24 configuraciones y más de 4 000 registros públicos con 17 hallazgos de costo-efectividad; es la candidata a replicación independiente, pero solo se leyó el resumen ([arXiv 2606.09004](https://arxiv.org/abs/2606.09004)).

### 3.3 Descartar (por ahora)

- **CAAFE y FeatLLM como herramientas.** CAAFE: validación aleatoria, ganancia medida sobre TabPFN, falló con 45 000 y 255 000 filas (límite de TabPFN, no necesariamente de CAAFE con XGBoost). FeatLLM: pensado para few-shot, sin licencia.
- **DS-Agent y la reimplementación MLE-STAR-Open como dependencias.** Sin archivo de licencia; no se puede inferir permiso.
- **AutoFeat.** Pensado para modelos lineales, sobrecarga ≈ 180x, estancado en PyPI.
- **Featuretools con Dask/Spark como camino de escala.** El soporte se eliminó en v1.31.0 aunque el README aún lo anuncie.
- **Databricks AutoML como generador de variables** (no genera lags ni ventanas y no viene integrado desde Runtime 18.0 ML), **H2O Driverless AI** (comercial, salida en MOJO y no en SQL, [NO VERIFICADO]), **TabPFN/TabICL** (límites de filas y pesos no comerciales) y **Feast/Hopsworks** (infraestructura fuera de UC sin ganancia clara para entrenamiento batch con un equipo).
- **Rankings de importancia (MDI, permutación, SHAP) como criterio de aceptación.** La importancia es dependiente del modelo y se diluye entre variables correlacionadas; MDI favorece variables de alta cardinalidad ([scikit-learn](https://scikit-learn.org/stable/modules/permutation_importance.html); [Strobl et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC1796903/)). Sirven para diagnosticar, no para decidir.
- **Scraping de notebooks de Kaggle** (sección 5).

### 3.4 Qué dice la literatura hipotecaria sobre las candidatas

**Evidencia.** El trabajo de referencia (Sirignano, Sadhwani y Giesecke, más de 120 millones de hipotecas, 1995-2014) encontró que el desempleo estatal tiene el mayor poder explicativo entre las variables, por encima de FICO y LTV, e incluyó conteos de atrasos de 30 y 60 días en los últimos 12 meses y "burnout" ([arXiv 1607.02470](https://arxiv.org/abs/1607.02470); versión vigente v2, marzo de 2018). En cambio, los estudios recientes con Freddie/Fannie reportan ganancias macro pequeñas o dependientes del diseño:

- Un modelo multiestado semiestructurado (Freddie Mac, cohortes 2016-2019, prueba fuera de tiempo) dice que añadir macro da "beneficio incremental limitado"; las cifras 0,741 a 0,753 de MultiAUC miden el componente neuronal frente a un GAM sin macro, no el efecto de la macro ([arXiv 2603.26309v1](https://arxiv.org/html/2603.26309v1)).
- Un modelo recurrente monótono (preprint de octubre de 2026, sin revisión por pares) encuentra que la macro como columna de entrada empeora el resultado, pero que **condicionar el modelo con macro** da +0,006 a +0,013 AUC en Freddie (confirmado y preregistrado internamente) y +0,015 a +0,021 en Fannie (estimación exploratoria, tres de cinco semillas post hoc), con el título "…the Necessity of Macro Conditioning" bajo cambio de régimen. También advierte que las etiquetas de 2020-2021 están distorsionadas por moratorias (forbearance) ([arXiv 2610.08869](https://arxiv.org/abs/2610.08869), corregido por I2).
- La parte espacio-temporal de LaGaBoost sumó solo +0,0056 AUC sobre la espacial en Freddie 1999-2022 ([arXiv 2410.02846v3](https://arxiv.org/html/2410.02846v3)). Ese paper no mide el aporte de la macro.
- Con control explícito de fuga en Fannie Mae 2023-2024, XGBoost obtiene AUROC ≈ 0,811-0,814 y la regresión logística ≈ 0,716-0,724; las variables más importantes en AutoGluon son meses desde originación, FICO, UPB actual y UPB original ([arXiv 2602.00120v1](https://arxiv.org/html/2602.00120v1)). La etiqueta de ese estudio es otra (≥ 1 en DLQ_STATUS), por lo que no es comparable con la nuestra.

**Propuesta propia.** Convertir a Gini (×2) los +0,006 a +0,021 AUC da +0,012 a +0,042 Gini, el mismo orden que la brecha de +0,026 a cubrir; por eso una familia "macro regional rezagada + LTV actualizado con HPI" es la primera apuesta razonable. Con cautelas: es un preprint, el resultado en Fannie es exploratorio, y nuestro panel (2020-2025) tiene poca variación macro nacional y moratorias en el arranque (la tasa de positivos por foto cae de 2,15 % en 2020 a 0,55 % en 2024, según `problema.md`). La macro nacional es constante entre préstamos del mismo mes, de modo que solo discrimina entre meses o regiones (inferencia de la nota C). Conviene además preguntarse qué LTV se probó: el LTV con valor original no equivale al mark-to-market de Fannie Mae, que usa un modelo interno de valoración ([Fannie Mae 10-Q Q1 2024](https://www.sec.gov/Archives/edgar/data/310522/000031052224000239/fnm-20240331.htm)). Que el LTV de LaGaBoost sea "sin actualizar por HPI" no se pudo cotejar en el texto del paper [NO VERIFICADO].

**Caso concreto para la guarda.** `problema.md` indica que `meses_seguimiento` marca la censura de cada préstamo. **Inferencia:** cualquier variable que dependa de cuántas filas tiene el préstamo (conteos o máximos de mes sobre toda la partición del préstamo, sin límite superior de ventana) revela si el préstamo termina antes por prepago o mora. Debe entrar como regla explícita de la guarda.

---

## 4. Diseño propuesto: tarjeta de conocimiento y ciclo propone → valida → mide → registra

Todo lo de esta sección es **propuesta propia**, salvo donde se cita una fuente. No cambia el pipeline actual: las variables siguen entrando por `features.extra`.

### 4.1 Tarjeta de conocimiento

No existe un estándar para "tarjeta de experimento de variable"; los análogos (Model Cards: uso previsto, evaluación, otra información; Datasheets: motivación, composición, usos recomendados; checklist de reproducibilidad de NeurIPS) aportan el patrón de secciones fijas ([Model Cards](https://arxiv.org/abs/1810.03993); [Datasheets](https://arxiv.org/abs/1803.09010); [Pineau et al.](https://jmlr.org/papers/v22/20-303.html)). Lo que más se aleja de ellos y más valor aporta es el campo de razón de fracaso y el estado de la guarda de fuga. El esquema debería validarse con las primeras 30-50 pruebas (nota F).

Campos mínimos: identidad y estado; hipótesis y familia; implementación (SQL, hash canónico, fuentes, ventana, convención de fecha, nulos); resultado de la guarda (estática, corte desplazado, alarma univariante); medición (línea base, división, semillas, delta con IC, p-valor, alfa asignado, regla de FDR, número de pruebas previas); veredicto con código de razón; reproducibilidad (run_id de MLflow, commit, versión de datos); procedencia (fuente, URL, licencia, tipo de uso); relaciones (tarjetas relacionadas, redundancias).

Ejemplo ilustrativo. Los valores marcados `<por medir>` son marcadores, **no resultados reales**; el SQL es un ejemplo de formato.

```yaml
id: feat-000123
schema_version: 1
estado: medida            # propuesta | guarda_ok | medida | aceptada | rechazada | inconclusa | obsoleta
creada_utc: 2026-10-24T14:02:00Z
proponente: {tipo: agente, modelo: <modelo>, run_id_propuesta: <run_id>}

hipotesis:
  enunciado: "Meses de atraso acumulados en los 6 meses previos predicen mora a 12 meses"
  mecanismo: "persistencia del deterioro de pago (burnout / cura parcial)"
  familia: dinamica_atraso
  fuente_idea: {tipo: literatura, url: "https://arxiv.org/abs/1607.02470",
                licencia: "n/a (idea reformulada)", uso: idea_reformulada}

implementacion:
  sql: |
    SUM(cuotas_atrasadas) OVER (PARTITION BY id_prestamo ORDER BY mes
        ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING)
  sql_hash_canonico: <hash del AST normalizado>
  tablas_fuente: [pffeat.bronze.panel_raw]
  ventana: {inicio: -6, fin: -1, unidad: mes}
  convencion_fecha: "el mes t se excluye; solo meses < t"
  nulos: "NULL para los primeros meses del préstamo"

guarda_fuga:
  estatica:        {version_reglas: v1, resultado: ok, reglas_disparadas: []}
  corte_desplazado:{T_a: <mes>, T_b: <mes>, filas_comparadas: <n>, max_abs_dif: 0.0, resultado: ok}
  alarma_univariante: {auc_univariante: <por medir>, umbral: <fijado antes de medir>, resultado: ok}

medicion:
  baseline_id: base-2026-10-v1       # el delta es CONDICIONAL a esta línea base
  datos_version: <versión Delta de panel_raw>
  split: {tipo: temporal_por_prestamo, purga_meses: 12, holdout_final_tocado: false}
  semillas: [0, 1, 2, 3, 4]          # pareadas con la línea base; ver n requerido por MDE
  delta_gini:   {media: <por medir>, ic95_bootstrap_prestamo: [<lo>, <hi>]}
  delta_pr_auc: {media: <por medir>, ic95_bootstrap_prestamo: [<lo>, <hi>]}
  mde_gini: <efecto mínimo detectable con n y σ_d medidos>
  prueba: {p_valor: <por medir>, alfa_asignado: <de la regla FDR>, regla: saffron_o_lord}
  costo: {tokens_llm: <n>, usd_llm: <x>, entrenamientos: <n>}

veredicto:
  resultado: inconclusa              # aceptada | rechazada | inconclusa
  codigos_razon: []                  # sin_senal | redundante_con | inestable_en_tiempo | fuga | costo | bajo_mde
  redundante_con: []
  explicacion: "<texto breve>"

reproducibilidad:
  mlflow_run_ids: [<run_id>]
  git_commit: <sha>
  versiones: {runtime: <dbr>, xgboost: <v>, sql_warehouse: <id>}

relaciones: {refuta: [], se_apoya_en: [], insight_semantico: []}
```

Tarjeta mínima para un rechazo estático (sin números, porque no hubo medición):

```yaml
id: feat-000124
estado: rechazada
implementacion: {sql: "LEAD(cuotas_atrasadas, 3) OVER (PARTITION BY id_prestamo ORDER BY mes)"}
guarda_fuga: {estatica: {resultado: rechazada, reglas_disparadas: [lead_o_following]}}
veredicto: {resultado: rechazada, codigos_razon: [fuga]}
```

**Tres tipos de memoria** (taxonomía episódica/semántica/procedural de las encuestas de memoria de agentes, [arXiv 2603.07670](https://arxiv.org/pdf/2603.07670)): las tarjetas son memoria episódica; los *insights* destilados periódicamente al estilo ExpeL ([arXiv 2308.10144](https://arxiv.org/abs/2308.10144)) son memoria semántica; las plantillas SQL validadas al estilo Voyager/AutoKaggle son memoria procedural ([Voyager](https://arxiv.org/abs/2305.16291); [AutoKaggle](https://arxiv.org/abs/2410.20424)). La evidencia de que la memoria ayuda viene de DS-Agent (+36 % en despliegue), AWM (+24,6 % y +51,1 % relativo) y Voyager (3,3x más ítems únicos); ninguna es sobre variables SQL tabulares ([DS-Agent](https://arxiv.org/abs/2402.17453); [AWM](https://arxiv.org/abs/2409.07429)). Tampoco hay evidencia de que guardar fracasos aporte más que guardar éxitos. Ambas cosas son hipótesis a medir con un A/B del agente con y sin KB bajo el mismo presupuesto de pruebas. Dos reglas propias: el delta de una tarjeta es condicional a `baseline_id` (si cambia el conjunto base, la tarjeta pasa a `obsoleta` hasta re-medirla); y el estado "inconclusa" (por debajo del MDE) debe distinguirse de "rechazada".

### 4.2 Ciclo propone → valida → mide → registra

0. **Preregistrar.** Antes de medir, escribir la tarjeta con hipótesis, familia, regla de decisión y MDE. Reduce la libertad de análisis posterior.
1. **Proponer.** El LLM recibe esquema, diccionario, resumen de la KB (consulta por familia y columnas) y un tope de tokens. Debe devolver SQL, ventana y convención de fecha declaradas. Limitar el espacio: familias con sustento (3.4), no 300 candidatas libres.
2. **Validar (sin entrenar).**
   a. *Guarda estática:* analizar el SQL con un parser (por ejemplo sqlglot, no evaluado en esta investigación) y rechazar `LEAD`/`FOLLOWING`, marcos de ventana que incluyan el mes t o posteriores, agregados sobre toda la partición del préstamo sin límite superior de ventana (incluido `COUNT(*)`/`MAX(mes)` y `meses_seguimiento`), uso de `malo_peor_mes_3 … 12` o de la etiqueta, y joins sin clave as-of. Ninguna herramienta encontrada hace análisis estático de fuga sobre SQL; las existentes cubren notebooks de scikit-learn/Keras/PyTorch o son univariantes (DataRobot ACE, Deepchecks PPS) ([ACM 10.1145/3808199](https://doi.org/10.1145/3808199); [Deepchecks](https://arxiv.org/pdf/2203.08491)). Que no exista una herramienta SQL equivalente es [NO VERIFICADO].
   b. *Prueba de corte T desplazado (ejecutable):* calcular la variable sobre los datos completos y sobre los datos truncados a T para varios T; los valores en filas con mes ≤ T deben coincidir exactamente. Es el equivalente ejecutable de la corrección point-in-time. No encontré una herramienta que la empaquete.
   c. *Alarma univariante:* un AUC univariante alto (como el ACE de DataRobot o el PPS de Deepchecks) y una brecha grande entre CV y prueba temporal son señales prácticas de fuga ([DataRobot](https://docs.datarobot.com/en/data/analyze-data/quality-check.html)).
   d. *Redundancia:* hash del AST normalizado y clúster de correlación contra las variables aceptadas; no medir duplicados.
3. **Medir en dos etapas.**
   - *Cribado:* submuestra de préstamos completos (nunca filas sueltas, para no mezclar meses del mismo préstamo entre folds), folds temporales con purga de 12 meses (la etiqueta mira 12 meses adelante, así que las filas de entrenamiento cuya ventana de etiqueta cruza el corte filtran información; la idea de purga/embargo proviene de López de Prado, fuente secundaria: [Wikipedia](https://en.wikipedia.org/wiki/Purged_cross-validation)) y pocas semillas. Solo pasa a confirmación lo que supere un umbral laxo.
   - *Confirmación:* datos completos, semillas pareadas con la línea base (el modelo base se calcula una vez por semilla y se reutiliza; cada candidata cuesta n entrenamientos, no 2n), n según σ_d medido en la prueba A/A, delta de Gini y de PR-AUC, IC95 por bootstrap por préstamo y un p-valor con varianza corregida o por permutación pareada (Dietterich 1998 reporta error tipo I inaceptable en el t-test pareado ingenuo sobre remuestreos; solo se leyó vía resumen secundario: [Dietterich 1998](https://web.engr.oregonstate.edu/~tgd/publications/dietterich-approximate-statistical-tests-nc1998.pdf)).
   - *Variables placebo:* añadir columnas permutadas dentro de cada mes para estimar empíricamente la distribución nula de los deltas (idea de variables "sombra" de Boruta: [Kursa y Rudnicki](https://www.jstatsoft.org/article/view/v036i11)).
   - *Agrupar por familia:* probar una familia (por ejemplo "ventanas de atraso") como una sola hipótesis reduce la multiplicidad y suele aumentar el efecto a detectar.
4. **Controlar la multiplicidad.** Holm o BH por lote; LORD/LOND/SAFFRON para el flujo continuo, con "riqueza de alfa" registrada en una tabla transaccional. LOND/LORD controlan FDR y mFDR en línea; el alpha-investing de Foster y Stine solo mFDR; hay un ajuste de LOND para dependencia arbitraria ([arXiv 1502.06197](https://arxiv.org/abs/1502.06197), v2 del 4-mar-2015). Como las pruebas comparten línea base, la dependencia es probable (inferencia de D). El nivel objetivo de FDR no tiene respaldo en las fuentes: un 10 % inicial sería una elección propia a decidir con Manu.
5. **Holdout intocado.** El último tramo cronológico etiquetable queda fuera del alcance del agente; se consulta solo al cerrar una versión del conjunto de variables, nunca por candidata, y cada consulta se registra. Alternativas: mecanismo tipo Thresholdout/Ladder para el holdout de decisión, o un tramo posterior walk-forward como confirmación ([Dwork et al. 1506.02629](https://arxiv.org/abs/1506.02629), que corrige la cita original de 1411.2664; [Blum y Hardt](https://arxiv.org/abs/1502.04585)). La validación debe ser externa al bucle del agente.
6. **Registrar siempre.** Cada prueba, con éxito o fracaso, genera tarjeta, run de MLflow y entrada en la tabla de alfa. Cada N pruebas, destilar *insights* semánticos.
7. **Reevaluar.** Las variables aceptadas se vuelven a medir al cambiar la línea base o al avanzar el tiempo; un PSI entre el periodo de entrenamiento y 2025 mitiga el riesgo de deriva por las tasas de 2022-2023 (práctica no verificada en fuente primaria).

**Tope de costo.** Fijar por corrida: máximo de tokens y de USD de LLM, máximo de candidatas por ronda, máximo de entrenamientos y regla de parada tras K rondas sin aceptación (heurística propia). Referencias de orden de magnitud del costo LLM, todas históricas y de otros contextos: DS-Agent USD 1,60 por ejecución, AIDE bajo USD 1,50 en Weco-Kaggle, CAAFE ≈ USD 0,50 por ejecución pequeña. **Inferencia:** el costo dominante aquí no es el LLM sino los entrenamientos de XGBoost sobre 11,4 M de filas (n semillas por candidata); el tope debe contar entrenamientos. No se halló tarifa numérica en USD/DBU para el cómputo (nota E).

**Qué se guarda dónde.**

| Destino | Contenido | Razón |
|---|---|---|
| **MLflow (runs)** | Parámetros: `card_id`, `sql_hash`, `baseline_id`, semilla, split, versión de datos. Métricas: Gini y PR-AUC por semilla (con `step`), delta, MDE. Etiquetas: familia, veredicto, `proponente`. Artefactos: SQL, informe de la prueba de corte desplazado, gráficos | Los parámetros y etiquetas son pares clave-valor de texto, las métricas admiten historial por `step` y los artefactos son archivos; la etiqueta sirve para buscar y vincular runs (fuente secundaria: [MLflow 2.21.3 tracking](https://mlflow.org/docs/2.21.3/tracking/tracking-api)) |
| **Tabla Delta en UC `kb_tarjetas`** | Una fila por tarjeta (campos de 4.1), con `run_id` hacia MLflow | Consulta por SQL, linaje y permisos en Unity Catalog; es lo que el agente consulta al proponer |
| **Tabla Delta `kb_pruebas_alfa`** | Una fila por prueba: p-valor, alfa asignado, riqueza restante, orden | El estado de la FDR en línea debe ser transaccional y auditable (propuesta) |
| **Tabla Delta `kb_insights`** | Reglas destiladas con tarjetas de respaldo y fecha de revisión | Memoria semántica |
| **Tabla Delta `kb_holdout_log`** | Cada consulta al holdout: quién, cuándo, para qué conjunto | Presupuesto del holdout |
| **Feature table de UC** (opcional) | Variables aceptadas, clave (préstamo, mes TIMESERIES) | Joins as-of, linaje; sin online store |

Recuperación de la KB: empezar con filtros SQL por familia, columnas y veredicto; la búsqueda híbrida (BM25 + vectores + RRF con k = 60, reordenador) es una propuesta sin respaldo en fuente primaria para código y puede diferirse hasta que haya cientos de tarjetas (nota F).

---

## 5. Repos y datasets de Kaggle para indexar primero

**Criterio (propuesta propia).** Indexar *ideas reformuladas* en tarjetas, con licencia y URL por fuente, y marcar todo como "no probado localmente" hasta re-medirlo con partición temporal. Si lo que se reutiliza es la idea de la variable y no el código, se reduce el riesgo de licencia y de fuga (nota F).

### 5.1 Repos y papers (prioridad alta a media)

| Prioridad | Fuente | Qué aporta | Riesgo |
|---|---|---|---|
| 1 | Papers hipotecarios con etiqueta o diseño cercano: [2410.02846](https://arxiv.org/html/2410.02846v3), [2603.26309](https://arxiv.org/html/2603.26309v1), [2610.08869](https://arxiv.org/abs/2610.08869), [2602.00120](https://arxiv.org/html/2602.00120v1), [1607.02470](https://arxiv.org/abs/1607.02470) | Candidatas de dominio (macro regional, HPI, burnout, WoE de vendedor/servicer/estado, agregados por ventana) | Etiquetas distintas (≥ 90 días, ≥ 1 cuota) y muestras de otras épocas; el preprint 2610.08869 no está revisado por pares; 2501.00034 ("feature redundancy paradox") mezcla Fannie y Freddie en el texto y no explicita cómo evitó fuga; no usar como evidencia |
| 2 | [`nikhilsab/LLMFE`](https://github.com/nikhilsab/LLMFE) (MIT) | Plantillas de especificación, bucle evolutivo, formato de funciones guardadas | Splits aleatorios; sin guarda temporal |
| 3 | [`WecoAI/aideml`](https://github.com/WecoAI/aideml) (MIT) | Diseño del *journal* (nodos, código, métricas) y su resumen en el prompt | Sin garantía temporal |
| 4 | [`openai/mle-bench`](https://github.com/openai/mle-bench) (código MIT) | Protocolo: al menos 3 semillas, media ± error estándar | Los datos de cada competencia tienen términos aparte; el leaderboard no acepta nuevos envíos mientras rediseñan la comparabilidad (nota H, 2026-04-24) |
| 5 | [Featuretools: *handling time*](https://featuretools.alteryx.com/en/stable/getting_started/handling_time.html) (BSD-3) y [Databricks: *Feature Views API*](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/feature-views-api-reference) | Semántica de cutoff, ventana [T−d, T), `delay` y `settling_delay` para diseñar `available_at` | Documentación, no código de fuga |
| 6 | [`eddyzzl/marvis-risk-agent`](https://github.com/eddyzzl/marvis-risk-agent) (MIT) | Memoria auditable y partición fuera de tiempo en un agente de riesgo | Solo README y algunos módulos revisados; calidad sin evaluar |
| 7 | [OpenFE](https://github.com/IIIS-Li-Group/OpenFE) (MIT) y [tsfresh](https://github.com/blue-yonder/tsfresh) (MIT) | Catálogo de operadores y de estadísticos de series | Sin garantía temporal; ver 3.2 |

### 5.2 Kaggle y datasets públicos

| Fuente | Valor | Riesgo y notas |
|---|---|---|
| **Home Credit Default Risk**, con las notas de [NoxMoon](https://github.com/NoxMoon/home-credit-default-risk) y [deepsense.ai](https://deepsense.ai/?p=18964) | Agregaciones por cliente sobre tablas históricas; deepsense construyó más de 10 000 variables a mano; una mejora de ≈ 0,003 en CV local fue el avance principal para una medalla de oro | Los autores advierten que sin folds agrupados por cliente las variables generadas dan una mejora irreal en CV (fuga por agrupación). Datos no temporales; relato de segunda mano |
| **Amex Default Prediction**, con el [artículo de NVIDIA](https://developer.nvidia.com/blog/predicting-credit-defaults-using-time-series-models-with-recursive-neural-networks-and-xgboost/) | Predicción de mora con extractos mensuales (el caso más cercano a un panel de estados mensuales) | El hilo del ganador no se pudo leer (solo el título); lo que se sabe del ganador viene de KDNuggets y un comentario de Reddit [NO VERIFICADO] |
| **IEEE-CIS Fraud Detection** | Es la competencia del 99,3 % de OpenFE | Dominio de fraude, no de mora |
| **Meta Kaggle**, **KGTorrent** ([arXiv 2103.10558](https://arxiv.org/abs/2103.10558v1), Zenodo v1.0.0, feb-2021) y **DistilKaggle** (MSR 2024) | Corpus de notebooks y metadatos | Contenido de Meta Kaggle y licencia de cada corpus [NO VERIFICADO]; leer la licencia de cada uno antes de usarlos |
| **Fannie Mae / Freddie Mac** (dato público, formato de 108 campos desde octubre de 2020) | Es nuestro dominio | Definiciones exactas de campos no leídas |

### 5.3 Términos de Kaggle y fuga en notebooks

**Hallazgo de I3 (Términos de Uso de Kaggle, vigentes desde el 22-jun-2025, [kaggle.com/terms](https://www.kaggle.com/terms), leídos con navegador el 2026-10-23).** La sección 9 dice que, para una "Public User Submission", el autor concede a Kaggle una licencia libre de regalías, perpetua, irrevocable y mundial, y concede a los demás usuarios de los Servicios una licencia para acceder a ella y usarla "as permitted by the functionality of the Services". Es decir, los derechos de terceros están acotados a lo que permite la funcionalidad de la plataforma (ver y copiar o bifurcar dentro de Kaggle), no a una licencia abierta general. **No fijan "Apache 2.0 por defecto"** (el término "Apache" no aparece); esa afirmación sigue siendo [NO VERIFICADO]. Las conductas prohibidas incluyen rastrear o raspar páginas, datos o contenido de los Servicios y copiar o almacenar una porción significativa del Contenido, lo que desaconseja el scraping de notebooks a escala. No se encontró una cláusula específica de entrenamiento de modelos de IA (búsqueda por "train", "AI model", "generative"), pero eso no prueba que no exista en las reglas de cada competencia. Alternativas: la API oficial o los corpus derivados citados, con su propia licencia. Revisión legal para uso comercial: pendiente, no resuelta aquí.

**Fuga en notebooks públicos.** Un estudio estático de cerca de 281 000 notebooks halló fuga generalizada en más de 100 000; las cifras de 55 % (preprocesamiento) en una muestra de Titanic y Housing provienen de diapositivas sin cotejar con el paper ([arXiv 2209.03345](https://arxiv.org/pdf/2209.03345)). Todo código externo entra como hipótesis sin validar.

---

## 6. Preguntas abiertas y límites de la investigación

**Preguntas que cambian el plan**
1. ¿Qué significa ±0,016? ¿Desviación estándar del Gini entre semillas con split fijo o con split variable? Define σ_d y todos los n de la tabla 1.1.
2. ¿Qué eran las 13 variables manuales? Si ya eran dinámicas de atraso, el siguiente salto debe venir de otra fuente de información (inferencia de G).
3. ¿Qué tan afinado y ensamblado está el XGBoost? Sin esto no se puede atribuir la brecha a variables.
4. ¿Cuál es el horizonte y la línea base vigentes? `problema.md` registra "Gini 0,72 ≈ AUC 0,86" como línea base y horizonte t+12 (0,83 % de positivos), con "algún mes de los 12 siguientes" (1,93 %) como alternativa; en esta consulta se describe una línea base de 0,694 y una meta externa de 0,72 con ~1,9 % de positivos. Además, si el solicitante se refería a AUC 0,70/0,72, el Gini sería 0,40/0,44. Hay que confirmarlo antes de comparar con la literatura.
5. ¿Cómo afectan la censura por prepago y las moratorias de 2020-2021 a la etiqueta? La literatura señala etiquetas distorsionadas por forbearance en esos años ([arXiv 2610.08869](https://arxiv.org/abs/2610.08869)).
6. ¿Cuántos *préstamos* positivos hay? El conteo de ~217 000 de G (11,4 M × 1,9 %) es de filas, no de préstamos, y las filas del mismo préstamo no son independientes; la muestra efectiva es el número de préstamos.
7. ¿Hay techo de información en los datos? No hay estimación publicada de techo por ruido de etiqueta para mora hipotecaria. La nota C indica que un AUC ≈ 0,847 en cohorte al día está por encima de referencias comparables más conservadoras (≈ 0,81-0,82 en Fannie 2023-2024; ≈ 0,77 en Freddie 1999-2022), pero las etiquetas y poblaciones no son comparables, así que alcanzar 0,72 Gini podría no ser posible [NO VERIFICADO].

**Lo que no hay evidencia de que funcione**
- AutoFE o LLM-FE contra un GBDT afinado en decenas de millones de filas, con split temporal y ~2 % de positivos: no se encontró ningún estudio, ni replicación independiente de CAAFE o LLM-FE.
- Retornos decrecientes del FE por encima de 1 M de filas: sin evidencia publicada.
- Que un feature store reduzca la tasa de fuga frente a SQL versionado con guarda: argumento de ingeniería, no resultado empírico.
- Que la KB mejore al agente en variables SQL: hipótesis a medir.
- Que la macro regional aporte en 2020-2025: indirecto y mixto.

**Fuentes que no se pudieron leer o verificar** (límites de método): artículo de *Science* sobre el holdout reutilizable (HTTP 403), Nadeau-Bengio 2003, Bouckaert-Frank, DeLong, Demšar y el original de Dietterich (solo resumen); el PDF de CAAFE para algunos datos (se verificó luego en I1); costos de MLE-STAR (Apéndice F), AutoKaggle y DS-Agent; manejo de fuga en AutoKaggle y DS-Agent; Kvamme et al. 2018 más allá del resumen; tablas de AUC de Sirignano; Blumenstock et al. (paywall); Reflexion, Voyager, ExpeL y AutoKaggle (cifras no cotejadas por I3); el hilo del ganador de Amex; los resultados 2025-2026 de REFeat, EFE, TOPOFE y SymboLLM-FE (solo resúmenes); la cifra de SIGMA sobre OpenFE (1 556 variables, F1 +0,2 %); 156 000 caracteres del HTML de TabPrep; el detalle del umbral de 30 000 M USD de SR 26-2; la licencia de los pesos de TabPFN y el estado de Streaming Feature Views. Los hallazgos negativos sobre Spark/Databricks en CAAFE, OpenFE, LLM-FE y AutoGluon son búsquedas de texto, no pruebas de ausencia.

---

## Conclusión

La investigación cambia la pregunta: no es "qué AutoFE usar" sino "cómo saber si algo mejoró". Con un efecto manual de +0,004 y un ruido de ±0,016, la literatura de AutoFE no ofrece respaldo transferible, porque se evaluó en datasets pequeños, con splits aleatorios y sin fuga temporal; lo transferible son los patrones (bucle evolutivo con memoria, ablación por bloque, verificador de fuga) y las herramientas estadísticas (varianza corregida, FDR en línea, holdout reutilizable). La apuesta de mayor valor esperado es un arnés que haga baratas y creíbles las pruebas, alimentado con pocas hipótesis de información nueva; si tras agotar esas familias el delta sigue por debajo del efecto mínimo detectable, el propio sistema habrá producido la evidencia para decir que 0,72 requiere otra fuente de datos o una definición distinta del problema.

El riesgo mayor es creerle al agente: un sistema que optimiza una métrica con ruido y cientos de candidatas encontrará "mejoras" que son azar o fuga. La separación entre quien propone (el LLM) y quien decide (guarda, medición pareada, FDR, holdout fuera de su alcance) es la decisión de diseño que más importa, y ninguna de las herramientas revisadas la trae resuelta para datos de panel en Spark.

---

## Anexo A. Correcciones aplicadas tras la verificación (I1, I2, I3)

| # | Nota original | Corrección aplicada | Verificación |
|---|---|---|---|
| 1 | G: el modelo base de CAAFE era regresión logística | El salto 0,798 a 0,822 es con **TabPFN** como clasificador; LR y RF dan 0,754 y 0,782 en la tabla (el texto del paper actual dice 0,749 y 0,783: inconsistencia interna menor) | I1 #1 |
| 2 | A: repo de CAAFE = fork `anirudhdagar/caafe` | Repo canónico `noahho/CAAFE` (el abstract enlaza `automl/CAAFE`, que redirige); el fork tiene 0 estrellas | I1 #4 |
| 3 | A: LLM-FE rango medio 1,47 (clasificación), 1,00 (regresión), "aceptado en ICLR 2026"; H: sin pruebas de significancia | v3: **1,42** y **1,10**; el venue es **TMLR** (con listado en ICLR 2026); **sí incluye Wilcoxon** de una cola (25 pares por dataset); los splits siguen siendo aleatorios | I1 #5 |
| 4 | A: OpenFE "único probado para tabular grande" | Solo corrió hasta ~36 000 filas y falló en 22 de 51 datasets; no está probado a 11,4 M | I1 #8 |
| 5 | H: MLE-STAR sin repo oficial | Existe `jaehyun513/MLE-STAR`, pero solo con ejemplos de salida y sin licencia; no es adoptable | I1 #11 |
| 6 | H: Featuretools soporta Dask para DFS | El README es residual; v1.31.0 (2024-05-14) eliminó Dask/PySpark; solo pandas | I1 #12, I2 #2 |
| 7 | C: 2610.08869 como evidencia de que la macro aporta poco | Como columna de entrada empeora; como condicionamiento da +0,006 a +0,021 AUC bajo cambio de régimen; el título defiende su necesidad. Además, el LaGaBoost no mide el aporte macro | I2 #11 |
| 8 | C: ResE-BiLSTM AUC 0,945-0,986 | Verificado: hasta 0,986 por cohorte (agregado 0,971 en 2009-2011); el mínimo de 0,945 no se reprodujo. Partición aleatoria, sin XGBoost | I2 #12 |
| 9 | C: SR 26-2 "más relevante para bancos con activos mayores a 30 000 M USD" | Cifra retirada por no hallarse en el texto de la carta; SR 26-2 (2026-04-17) sustituye a SR 11-7 y SR 21-8 y es guía interagencial | I2 #7 |
| 10 | C: LTV de LaGaBoost "sin actualizar por HPI" | No se pudo localizar en el paper: [NO VERIFICADO] | I2 #8 |
| 11 | C: Sirignano "v. julio 2016" | La versión vigente es v2 (marzo de 2018) | I2 #11 |
| 12 | D: Thresholdout en arXiv 1411.2664 | Corresponde a arXiv 1506.02629 y al artículo de *Science* 2015; 1411.2664 queda para el resultado teórico | I3 #4 |
| 13 | D: LOND/LORD feb-2015 | Versión vigente v2 del 4-mar-2015 | I3 #2 |
| 14 | D: p-valores de scikit-learn | Son de cola derecha (una cola) y de 100 puntuaciones pareadas | I3 #1 |
| 15 | E: estado de Feature Views abierto | **Public Preview** desde `databricks-feature-engineering` 0.16.0; el camino GA es la feature table con `timeseries_columns` | I3 #9 |
| 16 | E: rolling batch no se materializa | Excepción: online-only con `Last` + `RollingWindow` + `TableTrigger` | I3 #8 |
| 17 | E: Tecton "acordó adquirir / adquirió" | Anuncio oficial del 2025-08-22 y referencia posterior de Databricks como "acquired"; compra de activos según Fenwick (fuente secundaria). La integración con Feature Views sigue sin fuente | I3 #10 |
| 18 | F: Términos de Kaggle [NO VERIFICADO] | Leídos (sección 9 y cláusula de scraping); "Apache 2.0 por defecto" sigue [NO VERIFICADO] | I3 #13 |
| 19 | Todas: tabla sin dato de empaquetado de TabPrep | No está en PyPI; evidencia de un solo preprint | I1 #9 |
| 20 | Este informe, sobre D: factor de Bonferroni | Recalculado: z = 3,76 y factor ≈ 2,7 (D daba 3,6 y ≈ 2,5). Corrección propia, no de I | cálculo propio |

## Anexo B. Contradicciones entre fuentes y resultados que no replican

**Contradicciones entre fuentes (resolución)**
- *Fecha de Feature-engine:* PyPI 1.9.4 es del 2026-02-27; el release de GitHub `v1.9.4` es del 2026-07-21. Ambas son ciertas en su fuente; I1 la deja sin resolver. Usar la fecha de PyPI para disponibilidad por `pip`.
- *Actividad de Featuretools:* el push del 2026-09-11 (B) corresponde a otras ramas; el último commit en `main` es del 2024-11-13 (H, I1). Para actividad real usar la segunda fecha.
- *CAAFE en datasets grandes:* FeRG-LLM reporta fallo en Bank y Ethereum; I1 aclara que es un límite de la configuración CAAFE + TabPFN, no necesariamente de CAAFE con XGBoost.
- *Feature redundancy paradox:* el resumen dice Fannie Mae y la introducción y metodología dicen Freddie Mac (confirmado por I2). Además, los AUC (0,80-0,90) no explican cómo se evitó la fuga.
- *Kapoor y Narayanan:* 294 papers en la versión publicada contra 329 en el preprint; magnitud del caso Wang inconsistente entre versiones (0,14 a 0,015 en el working paper, 0,01 en arXiv). Muchlinski discute la crítica ([PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/)).
- *Tensión de fondo:* TabPrep afirma que el FE falta en los benchmarks modernos y que aporta ganancias comparables a la innovación de modelos; TabArena y McElfresh sostienen que tuning y ensamblado dominan. No son incompatibles (miden cosas distintas) pero siguen en tensión.
- *Macro:* Sirignano la ve dominante; los estudios recientes la ven limitada o útil solo como condicionamiento. Razones posibles (poca variación macro, macro constante dentro de un mes) son interpretación propia de la nota C, no de los autores.
- *Texto y tabla de AutoGluon/XGBoost en 2602.00120:* el AUROC de entrenamiento de XGBoost es 0,8902 en el texto y 0,8847 en la Tabla 2 (confirmado por I2).
- *Licencias:* DS-Agent tiene código público pero ninguna licencia; MLE-STAR-Open declara MIT en el README sin archivo de licencia. Código público no equivale a permiso de uso.
- *Verificador de fuga de MLE-STAR:* F decía que el abstract no lo menciona (cierto); el paper sí lo incluye (Tabla 5, I1 #10). Es de preprocesamiento, no temporal.

**Resultados que no replican, no se sostienen o son dudosos**
- *LLM-FE en adult:* 0,874 contra 0,873 base, es decir, ruido; la ganancia media de XGBoost (0,820 a 0,840) está en el orden de ±0,020-0,022 entre splits.
- *MLE-STAR sin verificador de fuga:* la mejora de validación (0,8188 a 0,8677) no se trasladó al test (0,8033 a 0,7343).
- *OpenFE en OCTree:* sin ganancia (26,44 contra base 25,87); CAAFE-GPT-4o reduce el error de 25,87 a 25,43 (−1,7 %) (confirmado por I1).
- *OpenFE en TabPrep:* falló en 22 de 51 datasets.
- *Caso de guerra civil (Kapoor y Narayanan):* al corregir la fuga, los modelos complejos dejaron de superar a la regresión logística, salvo un caso.
- *Cifras de OpenFE de SIGMA* (1 556 variables, F1 +0,2 %): [NO VERIFICADO] contra el texto.
- *Resultados hipotecarios con AUC > 0,9:* ResE-BiLSTM usa partición aleatoria y no incluye XGBoost; "98 % de exactitud" en repositorios escolares es inservible (clases balanceadas o fuga). Los saltos grandes suelen venir de variables que revelan el estado actual o de fuga.
- *Replicación independiente:* no existe de CAAFE ni LLM-FE contra un GBDT afinado con presupuesto igualado.

---

## Lista de fuentes

Todas consultadas el 2026-10-23 (por los investigadores A–I), salvo las indicadas. Las fechas entre paréntesis son de publicación o de última versión citada por las notas.

**Documentos locales del proyecto (solo lectura):** `docs/problema.md` (datos verificados el 22-oct-2026) y `decisions.md`.

**Agentes y AutoFE con LLM**
- CAAFE: https://arxiv.org/pdf/2305.03403 (2023); https://github.com/noahho/CAAFE; https://pypi.org/pypi/caafe/json
- FeatLLM: https://arxiv.org/html/2404.09491v2 (2024); https://github.com/Sungwon-Han/FeatLLM
- LLM-FE: https://arxiv.org/html/2503.14434 (v3, may-2026); https://arxiv.org/abs/2503.14434; https://github.com/nikhilsab/LLMFE; https://iclr.cc/virtual/2026/10018706
- FeRG-LLM: https://arxiv.org/pdf/2503.23371 (mar-2025); OCTree: https://arxiv.org/pdf/2406.08527 (jun-2024)
- Küken et al.: https://arxiv.org/abs/2410.17787; LATTEArena: https://arxiv.org/abs/2606.09004 (8-jun-2026); usabilidad de AutoFE: https://arxiv.org/abs/2508.13932
- REFeat https://arxiv.org/abs/2506.20357; MALMAS https://arxiv.org/abs/2604.20261; EFE https://arxiv.org/abs/2607.01548; TOPOFE https://arxiv.org/abs/2607.23286; SymboLLM-FE https://arxiv.org/abs/2608.28408; SIGMA https://arxiv.org/pdf/2608.17948; MDPI https://doi.org/10.3390/ai7070245
- AIDE: https://arxiv.org/abs/2502.13138; https://arxiv.org/html/2502.13138v1; https://github.com/WecoAI/aideml
- MLE-bench: https://arxiv.org/abs/2410.07095; https://github.com/openai/mle-bench
- MLE-STAR: https://arxiv.org/html/2506.15692 (27-may-2025); https://github.com/jaehyun513/MLE-STAR; https://github.com/WalkingDevFlag/MLE-STAR-Open
- AutoKaggle: https://arxiv.org/abs/2410.20424; https://github.com/multimodal-art-projection/AutoKaggle
- DS-Agent: https://arxiv.org/abs/2402.17453; https://github.com/guosyjlu/DS-Agent
- Data Interpreter: https://arxiv.org/pdf/2402.18679; https://github.com/FoundationAgents/MetaGPT
- MARVIS-Agent: https://github.com/eddyzzl/marvis-risk-agent

**AutoFE clásico, plataformas y modelos fundacionales**
- OpenFE: https://arxiv.org/abs/2211.12507; https://github.com/IIIS-Li-Group/OpenFE; https://pypi.org/pypi/openfe/json
- TabPrep: https://arxiv.org/abs/2606.02384; https://arxiv.org/html/2606.02384; https://github.com/atschalz/tabprep
- Featuretools: https://featuretools.alteryx.com/en/stable/getting_started/handling_time.html; https://github.com/alteryx/featuretools/releases; https://pypi.org/pypi/featuretools/json
- tsfresh: https://tsfresh.readthedocs.io/en/latest/text/large_data.html; https://tsfresh.readthedocs.io/en/latest/text/forecasting.html; https://github.com/blue-yonder/tsfresh/releases
- AutoFeat: https://github.com/cod3licious/autofeat; https://arxiv.org/abs/1901.07329
- Feature-engine: https://pypi.org/pypi/feature-engine/json
- AutoGluon: https://auto.gluon.ai/stable/tutorials/tabular/tabular-feature-engineering.html; https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html
- H2O Driverless AI: https://docs.h2o.ai/driverless-ai/1-10-lts/docs/userguide/feature-engineering.html; https://docs.h2o.ai/driverless-ai/1-10-lts/docs/userguide/time-series.html
- Databricks AutoML: https://docs.databricks.com/aws/en/machine-learning/automl/
- TabPFN: https://github.com/PriorLabs/TabPFN; TabICL: https://github.com/soda-inria/tabicl
- Databricks Feature Engineering: https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/time-series; https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/feature-views-api-reference; https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/materialized-features; https://docs.databricks.com/aws/en/release-notes/feature-store/databricks-feature-store; https://www.databricks.com/blog/tecton-joining-databricks-power-real-time-data-personalized-ai-agents (2025-08-22)
- Feast: https://docs.feast.dev/getting-started/concepts/point-in-time-joins; https://github.com/feast-dev/feast

**Benchmarks tabulares**
- TabArena: https://arxiv.org/abs/2506.16791; Grinsztajn et al.: https://arxiv.org/abs/2207.08815; McElfresh et al.: https://arxiv.org/abs/2305.02997

**Mora hipotecaria, crédito y regulación**
- https://arxiv.org/abs/1607.02470; https://arxiv.org/html/2410.02846v3; https://arxiv.org/html/2603.26309v1; https://arxiv.org/abs/2610.08869; https://arxiv.org/pdf/2501.00034; https://arxiv.org/html/2602.00120v1; https://arxiv.org/html/2508.00415v1
- Blumenstock et al.: https://ideas.repec.org/a/taf/tjorxx/v73y2022i1p26-38.html
- Fannie Mae 10-Q Q1 2024: https://www.sec.gov/Archives/edgar/data/310522/000031052224000239/fnm-20240331.htm
- Fed SR 26-2: https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm
- Home Credit: https://github.com/NoxMoon/home-credit-default-risk; https://deepsense.ai/?p=18964; Amex: https://developer.nvidia.com/blog/predicting-credit-defaults-using-time-series-models-with-recursive-neural-networks-and-xgboost/

**Fuga, selección y estadística**
- Kapoor y Narayanan: https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/ (2023-08-04); DataRobot: https://docs.datarobot.com/en/data/analyze-data/quality-check.html; Deepchecks: https://arxiv.org/pdf/2203.08491; detección estática en notebooks: https://doi.org/10.1145/3808199; Yang et al.: https://arxiv.org/pdf/2209.03345
- scikit-learn: https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html; https://scikit-learn.org/stable/modules/permutation_importance.html
- Javanmard y Montanari: https://arxiv.org/abs/1502.06197; SAFFRON: https://arxiv.org/abs/1802.09098; statsmodels: https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html
- Dwork et al.: https://arxiv.org/abs/1506.02629 y https://arxiv.org/abs/1411.2664; Ladder: https://arxiv.org/abs/1502.04585; Cawley y Talbot: https://www.jmlr.org/papers/v11/cawley10a.html; Benavoli et al.: https://arxiv.org/abs/1606.04316; Strobl et al.: https://pmc.ncbi.nlm.nih.gov/articles/PMC1796903/; Boruta: https://www.jstatsoft.org/article/view/v036i11; Dietterich 1998: https://web.engr.oregonstate.edu/~tgd/publications/dietterich-approximate-statistical-tests-nc1998.pdf; validación purgada (secundaria): https://en.wikipedia.org/wiki/Purged_cross-validation

**Memoria, KB y Kaggle**
- ExpeL https://arxiv.org/abs/2308.10144; Reflexion https://arxiv.org/abs/2303.11366; AWM https://arxiv.org/abs/2409.07429; Voyager https://arxiv.org/abs/2305.16291; encuesta de memoria https://arxiv.org/pdf/2603.07670
- MLflow: https://mlflow.org/docs/2.21.3/tracking/tracking-api (fuente secundaria para el esquema de runs)
- Model Cards https://arxiv.org/abs/1810.03993; Datasheets https://arxiv.org/abs/1803.09010; checklist de reproducibilidad https://jmlr.org/papers/v22/20-303.html
- Términos de Kaggle: https://www.kaggle.com/terms (vigentes 2025-06-22); KGTorrent https://arxiv.org/abs/2103.10558v1
