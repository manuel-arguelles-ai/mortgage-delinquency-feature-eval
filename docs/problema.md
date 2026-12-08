# Problema de ML: detectar hipotecas que caerán en mora

Origen: pedido de un revisor externo (chat del 20-oct-2026): «modelo de clasificación de bancos gringos para detectar morosos».
El panel es una versión preparada del conjunto público de Fannie Mae; el diccionario marca qué columnas vienen ya construidas.

## Datos (verificados el 22-oct-2026)
- `~/Downloads/behavioral_panel_es.parquet` (110 MB; la copia « (1)» es idéntica, mismo md5) y `diccionario_behavioral_panel.xlsx` (también idéntico).
- Fannie Mae Single-Family Loan Performance: **11.377.904 filas, 267.361 hipotecas, 44 columnas, enero 2020 a diciembre 2025 (72 meses)**.
  Una fila por hipoteca y mes (`id_prestamo`, `mes`).
- Columnas: `cuotas_atrasadas` (dq), saldo, tasas, LTV, DTI, puntaje de crédito, estado, tipo de vivienda, etc.; 9 de ellas con vacíos relevantes (cónyuge 55 %, seguro 55 %).

## Etiqueta (cerrada con el solicitante el 22-23 oct-2026)
- **No viene en el archivo.** Definición vigente: `moroso = cuotas_atrasadas >= 2` (umbral del solicitante) **en algún mes de los 12 siguientes** (modo `ever`; «próximos 12 meses», confirmado por el solicitante). Positivos: **1,93 %** de las filas etiquetadas.
- Definición alternativa de referencia (`point`, solo el mes t+12): 0,83 % de positivos; se mantiene como sensibilidad (`docs/auditoria_etiqueta.md`). No se usa el estándar de 90 días (3 cuotas).
- `meses_seguimiento` marca la censura: solo las filas con 12 meses de seguimiento (8.294.180) tienen etiqueta válida. **No puede usarse como variable** (la guarda lo rechaza).
- **Población y métrica (solicitante):** el modelo es siempre sobre clientes al día; la métrica es **Gini en la prueba** (no AUC); split por años (entrena los anteriores, prueba los últimos).

## Línea base y meta
- **Meta del solicitante: Gini 0,72** (sobre clientes al día, prueba 2024). Había dicho primero 0,70.
- **Línea base propia (23-oct): Gini 0,694 ± 0,016** entre semillas (5 semillas, XGBoost original). La cifra 0,712 de la semilla 42 era la más favorable.
- Gini = 2·AUC − 1: 0,72 equivale a AUC ≈ 0,86. Con ~1,9 % de positivos el AUC se ve optimista; se reporta también PR-AUC.
- Se desconocen los datos y las variables exactas con que el solicitante midió su cifra («las variables ya están construidas»); la comparación es por definición declarada, no verificada.

## Hallazgos que condicionan el diseño
- **Desbalance fuerte:** malo = **0,83 %** de las filas con etiqueta. Entre los que están al día en t (dq = 0), 0,50 %. Usar PR-AUC, no accuracy.
- **La tasa cambia con el tiempo:** 2,15 % (fotos de 2020), 0,92 % (2021), 0,72 % (2022), 0,68 % (2023), 0,55 % (2024). Un split aleatorio mezclaría épocas; hace falta **split temporal**, como en el PF.
- **Fuga:** las columnas `malo_peor_mes_3 … 12` ya miran el futuro. **No pueden ser variables.**
- **Hipotecas repetidas:** cada hipoteca aporta hasta 60 filas casi iguales. El split debe separar por hipoteca o por tiempo para no filtrar entre entrenamiento y prueba.

## Por qué calza con el agente de feature engineering
Las variables crudas son casi todas estáticas al desembolso. Lo que predice la mora está en la **dinámica** (rezagos y tendencias de cuotas atrasadas, cambio de saldo, tasa actual frente a la original, antigüedad), que hay que construir con ventanas anteriores a t. Es justo lo que el agente debe proponer y validar.
