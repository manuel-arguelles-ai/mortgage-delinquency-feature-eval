# Resultado final

Generado el 2026-10-23 05:35 por `tools/resultado_final.py` (commit `18d7624`). Test 2024, etiqueta `ever` (moroso = 2 cuotas en algún mes de los 12 siguientes), **clientes al día**, 5 semillas pareadas.

## Resultado
**Gini medio de la configuración final: 0.7239** (desviación entre semillas 0.0018; IC95 de la media entre semillas 0.7216 a 0.7261; IC95 por bootstrap de préstamos, promedio de las semillas: 0.7023 a 0.7458).
Meta del solicitante (Gini 0,72): **alcanzada en media** (+0.0039). Ojo: el IC95 por bootstrap de préstamos (la incertidumbre del conjunto de prueba) incluye valores por debajo de 0,72, así que la meta se alcanza en media, no con certeza. Mejora total sobre la línea base original: **+0.0304**.

**Descomposición pareada en el test (5 semillas):**
- Excluir 2020 del entrenamiento (moratorias): **+0.0033** (error estándar 0.0010, p = 0.027). Confirma lo visto en validación (split B: +0,0285).
- Añadir la familia `ltv` (aceptada en validación con +0,0058): **+0.0001** (error estándar 0.0009, p = 0.954). **No se confirma en el test**: no aporta un efecto medible sobre el modelo sin ella. Por parsimonia convendría dejarla fuera; no se cambió la configuración final con este dato (decidir con el test sería reutilizar el holdout).

| Configuración | Gini medio | Desviación | IC95 de la media (entre semillas) | IC95 bootstrap de préstamos (promedio) |
|---|---|---|---|---|
| Línea base original (30 % de préstamos, depth 5, spw ~90) | 0.6935 | 0.0160 | — | — |
| Modelo final, 42 variables base, entrena 2020-01→2022-12 | 0.7206 | 0.0023 | 0.7177 a 0.7234 | 0.6977 a 0.7440 |
| Modelo final, 42 variables base, entrena desde 202101 | 0.7238 | 0.0031 | 0.7200 a 0.7276 | 0.7020 a 0.7470 |
| Modelo final + familias aceptadas (ltv), entrena desde 202101 | 0.7239 | 0.0018 | 0.7216 a 0.7261 | 0.7023 a 0.7458 |

El lote 2 itera sobre el diagnóstico (refi, macro y burnout usan el nivel de la tasa o del desempleo, que cambia de régimen entre entrenamiento y prueba): `macro_rel` usa desviaciones respecto al promedio nacional del mismo mes y `ltv_mas` extiende la familia aceptada; `ltv_mas` se compara contra `ltv`. Ninguna se acepta.

La mejora por el solo cambio de modelo (sin variables nuevas y entrenando 2020-2022) frente a la base original es **+0.0271**: es la mayor parte del avance.

## Familias de variables nuevas (evaluadas en validación; Holm entre 4 en el lote 1 y entre las 6 pruebas en el lote 2)
| Familia | Delta Gini | p ajustado | Aceptada |
|---|---|---|---|
| ltv | 0.0058 | 0.0242 | sí |
| refi | -0.0139 | 0.0242 | no |
| macro | -0.0146 | 0.0105 | no |
| burnout | -0.0168 | 0.0118 | no |
| macro_rel (lote 2) | -0.0005 | 1.0 | no |
| ltv_mas (lote 2) | -0.0010 | 1.0 | no |

Detalle de la medición en `docs/medicion.md`; auditoría de etiqueta en `docs/auditoria_etiqueta.md`; guardas validadas por mutación en `tests/`.

## Consultas al test (desde la spec)
Registro en `docs/holdout_log.jsonl`; límite 3. Consultas previas a la spec (línea base, lote 01, «todos frente a al día») contaminan el test para decisiones antiguas; las decisiones de esta spec se tomaron en validación.

## Límites
- Un solo conjunto de prueba (2024) y 5 semillas; el IC95 entre semillas con 5 réplicas es ancho.
- Las series externas usan la última versión publicada, no la de tiempo real (revisiones no reconstruibles).
- La definición de horizonte se confirmó de palabra con el solicitante («próximos 12 meses»); no vimos su código ni su lista de variables, así que la comparación con el 0,72 del solicitante es de la misma definición declarada, no verificada.
- Las mejoras del modelo se eligieron en validación (otra época, otra tasa de morosidad) y se confirmaron en el test.
- No se evaluó el costo de producción ni la estabilidad más allá de 2024.
