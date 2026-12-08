# Decisiones abiertas

Ninguna está tomada. Cada una se cierra con un dato, no con una preferencia.

## 1. Qué es la «solución de feature engineering»
- **A. Agente que propone variables.** Lee esquema y perfil de las tablas, propone variables como SQL con corte T y las valida solo.
- **B. Feature store en Unity Catalog** (Databricks Feature Engineering): variables versionadas y consultas point-in-time.
- **C. Generación automática** (Featuretools/tsfresh) y filtrado por importancia, sin LLM.
- **Combinaciones:** A+B es lo más completo; C sirve como línea base para medir si el agente aporta algo.

## 2. Cómo se mide que una variable ayuda
Delta de PR-AUC en el corte de prueba contra el modelo sin esa variable, con bootstrap (como en el PF: IC95 de la diferencia).
Una variable que no mejora fuera de muestra se descarta.

## 3. Guardas obligatorias
- Fuga: toda variable declara su ventana y solo puede usar `fecha < T`; se comprueba ejecutando con T desplazado.
- Trazabilidad: cada variable guarda quién la propuso, su SQL, la corrida y la versión de los datos.
- Costo: tope de llamadas al modelo por corrida.

## 4. Pendientes de partida
- ~~Dataset y problema de ML~~ → definidos en `docs/problema.md` (panel Fannie Mae, mora a 12 meses). Umbral cerrado (2 cuotas, por el solicitante); **falta confirmar el horizonte** y la línea base (Gini 0,72 ≈ AUC 0,86).
- ~~Carga del panel y catálogo~~ → hechos el 22-oct: `pffeat` creado (`infra/01_catalogo.sql`), panel en `bronze.panel_raw` (11.377.904 filas, 267.361 préstamos, 202001–202512, partición por `mes`), validado con 4 reglas bloqueantes en 0 fallos. Job `pf_feat_pipeline` (carga parametrizable). **Aún no se probó** con otro archivo o con `rename_json`.
- Elegir el modelo del agente y dónde corre (Foundry, Databricks Model Serving o API externa).
