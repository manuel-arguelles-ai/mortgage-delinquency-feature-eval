# Spec: pipeline de mora hipotecaria con evidencia de mejora

Versión 1 · 2026-10-23 · Dueño: Manu · Revisor de la definición de problema: el solicitante
Fuentes: `docs/problema.md`, `docs/decisions.md`, `docs/investigacion-feature-agents.md` (informe de la investigación) y los resultados propios de 22-23 oct.
Los criterios viven en `docs/criterios.json` y se verifican con `python3 tools/criterios.py verificar`. Las tablas de este documento se generan desde ahí.

## 0. Estado de cierre (2026-10-23)
**Resultado en el test 2024, clientes al día, etiqueta `ever`, 5 semillas pareadas: Gini 0,7239** (IC95 entre semillas 0,722 a 0,726; IC95 por bootstrap de préstamos 0,702 a 0,746) frente a la línea base original de 0,694 y la meta de 0,72. Los tres niveles de éxito: *mínimo* cumplido (+0,030 demostrado), *objetivo* cumplido en media (con la salvedad del IC por bootstrap), *pleno* a falta de las firmas de personas (G-04, F1-06, F4-03, F5-01).
Qué movió el número, medido de forma pareada: el cambio de modelo (depth 3, sin reponderar morosos, todos los préstamos) explica **+0,027**; excluir 2020 del entrenamiento **+0,003**; la familia de variables `ltv` aceptada en validación **no se confirma en el test** (+0,0001); `refi`, `macro` y `burnout` empeoran por usar niveles que cambian de régimen. Detalle: `docs/resultado_final.md`. Avance vivo: `python3 tools/tablero.py --abrir`.

## 1. Objetivo y definición de éxito
Un clasificador de hipotecas que se atrasarán, medido donde el solicitante lo mide, con una mejora **demostrada** y reproducible.

| Elemento | Definición vigente | Estado |
|---|---|---|
| Moroso | `cuotas_atrasadas >= 2` | cerrado por el solicitante |
| Horizonte | 12 meses; modo `ever` (en algún mes de t+1..t+12) | **por confirmar** (el solicitante dijo «próximos 12 meses», no distinguió `ever`/`point`) |
| Población evaluada | clientes al día en t (`cuotas_atrasadas == 0`) | cerrado por el solicitante |
| Split | temporal: entrena 2020-01→2022-12, prueba 2024-01→2024-12 (hueco de 12 meses) | cerrado (solicitante: «años anteriores para entrenar») |
| Métrica | Gini = 2·AUC − 1, en la prueba | cerrado: **es Gini, no AUC** (confirmado) |
| Línea base propia | **0,694** (± 0,016 entre semillas), 5 semillas | medido el 2026-10-23 |
| Meta | **>= 0,72** (la cifra del solicitante) | |

**Éxito en tres niveles:** *mínimo* = mejora demostrada de >= +0,010 (supera el ruido); *objetivo* = media >= 0,72 con IC95 reportado; *pleno* = lo anterior más guarda de fuga validada por mutación y todo reproducible desde un comando.

## 2. Alcance
**Dentro:** medición del ruido, auditoría de etiqueta y guarda, afinado del modelo, cuatro familias de variables con información nueva, agente que propone dentro de lo aceptado y base de conocimiento como bitácora de tarjetas.
**Fuera (por ahora):** barrido masivo de GitHub/Kaggle (los Términos de Kaggle de jun-2025 prohíben copiar a escala; solo ideas reformuladas con URL y licencia), AutoFE generalista (OpenFE, CAAFE, LLM-FE: sin evidencia a esta escala), feature store online, búsqueda vectorial.

## 3. Principios (de la investigación y del método de requisitos verificables)
1. **Medir antes de generar.** Sin conocer el ruido, un delta de +0,004 no significa nada.
2. **Quien propone no decide.** El LLM propone; la guarda, la medición pareada, el control de falsos descubrimientos y el holdout deciden.
3. **Un control que nunca se puso en rojo no es un control.** Cada guarda tiene una prueba por mutación que la pone en rojo a propósito. (Aplicado: la guarda actual detecta 3 de 7 fugas sembradas.)
4. **Tres números, nunca uno.** Se reporta lo verificable por máquina, lo que firma una persona y lo pendiente por separado.
5. **El test ya no está virgen.** El test 2024 se consultó para la línea base, el lote 01 y la comparación «todos vs al día». Las decisiones nuevas se toman en validación; el test se consulta como máximo 3 veces desde esta spec y cada consulta se registra.
6. **Todo parametrizable.** Cada cambio entra por `config/defaults.json` u `overrides`, no por código.

## 4. Fases
Dependencias: F0 y F1 pueden ir en paralelo; F2 requiere F0 (para saber qué mejora es real); F3 requiere F1 y F2 (guarda validada y modelo no sobreajustado); F4 requiere F3; F5 cierra.

### Criterios globales (G)
<!-- criterios:G (generado por tools/criterios.py md; no editar a mano) -->
| ID | Tipo | Criterio | Estado |
|---|---|---|---|
| G-01 | corrida | Meta: Gini medio en clientes al día (test 2024, etiqueta ever, 12 meses, umbral 2) >= 0,72 sobre 5 semillas | ✅ cumple |
| G-02 | auto | El resultado final se reporta con IC95 por bootstrap de préstamos, no solo con la media | ✅ cumple |
| G-03 | auto | El test 2024 se consulta como máximo 3 veces desde la spec, y cada consulta queda en el registro (las previas se listan como contaminación conocida) | ✅ cumple |
| G-04 | manual | Un número reportado se reproduce desde su run_id y commit con un solo comando, dentro de la tolerancia de semilla | ⏳ pendiente |
| G-05 | auto | La suite de guarda anti-fuga (tests/test_guarda.py) pasa; la auditoría de corte T se mide aparte en F1-03 | ✅ cumple |
| G-06 | auto | Antes del 1-nov-2026 las tablas de resultados y las métricas están exportadas fuera de Azure | ✅ cumple |
| G-07 | decision | el solicitante confirma la definición de etiqueta: 12 meses «en algún mes» (ever) o «exactamente en el mes 12» (point); queda escrita en problema.md | ✅ cumple |
<!-- /criterios:G -->

### F0 · Medición (1 día)
Calibrar cuánto ruido tiene la diferencia entre dos corridas, para saber qué efecto es detectable.
Tareas: réplicas base contra base con variable placebo permutada por mes; separar varianza de datos (muestra de préstamos) de varianza de entrenamiento (semilla con split fijo); bootstrap por préstamo en el evaluador; reconciliar `problema.md`.
<!-- criterios:F0 (generado por tools/criterios.py md; no editar a mano) -->
| ID | Tipo | Criterio | Estado |
|---|---|---|---|
| F0-01 | corrida | Prueba A/A: al menos 10 réplicas pareadas base contra base con una variable placebo (permutada dentro de cada mes) | ✅ cumple |
| F0-02 | auto | Quedan documentados σ de la diferencia pareada y el efecto mínimo detectable (MDE) para 5 semillas | ✅ cumple |
| F0-03 | auto | El evaluador calcula IC95 por bootstrap sobre préstamos y lo guarda en la bitácora | ✅ cumple |
| F0-04 | auto | Se separa la varianza de datos (muestra de préstamos) de la de entrenamiento (semilla del modelo con split fijo) y se documenta cuál domina | ✅ cumple |
| F0-05 | auto | problema.md refleja lo vigente: ever, 12 meses, ~1,9 % de positivos, base 0,694 y meta 0,72 como Gini | ✅ cumple |
<!-- /criterios:F0 -->

### F1 · Auditoría de etiqueta y guarda (1 día, en paralelo con F0)
Tareas: reescribir la guarda para cerrar los 4 huecos (ventana sin marco, `count(*)` de partición, `meses_seguimiento`, `max(indice_mes)` de partición) con validación por mutación; prueba ejecutable de corte T desplazado; política de censura terminal; efecto de las moratorias 2020-2021; seguimiento manual ciego de 5 préstamos.
<!-- criterios:F1 (generado por tools/criterios.py md; no editar a mano) -->
| ID | Tipo | Criterio | Estado |
|---|---|---|---|
| F1-01 | auto | La guarda rechaza los 9 casos de fuga sembrados (lead, FOLLOWING, malo_peor_mes_*, ventana sin marco sobre toda la partición, count(*) de partición, meses_seguimiento, max(indice_mes) de partición, orden no temporal, subconsulta), acepta las legítimas y las 42 variables vigentes _(Antes de la corrección detectaba 3 de 7 (medido el 2026-10-23).)_ | ✅ cumple |
| F1-02 | auto | Validación por mutación: la prueba de corte T desplazado se pone en rojo con una variable con fuga sembrada, tanto en variables del panel como en series externas (T a mitad de trimestre) | ✅ cumple |
| F1-03 | corrida | La prueba de corte T desplazado da diferencia 0 para todas las variables vigentes (42 base + aceptadas) | ✅ cumple |
| F1-04 | corrida | Política de censura terminal_delinquent_as_bad probada con 5 semillas y su efecto sobre el Gini registrado | ✅ cumple |
| F1-05 | auto | Efecto de las moratorias 2020-2021 medido (entrenar desde 2021-07 frente a 2020-01) y escrito en la auditoría de etiqueta | ✅ cumple |
| F1-06 | manual | Seguimiento manual a ciegas de 5 préstamos: valores de 3 variables y de la etiqueta recalculados a mano desde el panel coinciden con las tablas gold | ⏳ pendiente |
<!-- /criterios:F1 -->

### F2 · Modelo (1-2 días; la ronda 1 ya está hecha)
Ronda 1 (validación, 3 semillas): depth 3 +0,022; spw 1 +0,015; 60 % de datos +0,012; depth 7 −0,029; regularización y tasa de aprendizaje sin evidencia.
**Ronda 2:** combinar depth 2-4, `scale_pos_weight` 1, 60-100 % de préstamos y parada temprana en >= 4 configuraciones, sobre el mismo split de validación. Elegir la mejor; confirmarla **una vez** en el test con 5 semillas y escribir los resultados en `pffeat.gold.resultado_final`.
<!-- criterios:F2 (generado por tools/criterios.py md; no editar a mano) -->
| ID | Tipo | Criterio | Estado |
|---|---|---|---|
| F2-01 | auto | Ronda 2 definida con al menos 4 configuraciones que combinan los ganadores de la ronda 1 | ✅ cumple |
| F2-02 | auto | La configuración se elige solo con el split de validación (el mismo de la ronda 1) | ✅ cumple |
| F2-03 | corrida | La configuración elegida se confirma una sola vez en el test 2024 con 5 semillas | ✅ cumple |
| F2-04 | corrida | Mejora media >= +0,010 de Gini en clientes al día frente a la base 0,694 | ✅ cumple |
| F2-05 | auto | La configuración ganadora queda como valor por defecto en config/defaults.json (todo sigue parametrizable) | ✅ cumple |
| F2-06 | auto | El entrenamiento admite parada temprana controlada por configuración | ✅ cumple |
<!-- /criterios:F2 -->

### F3 · Familias con información nueva (2-3 días)
Una hipótesis por familia, mismo protocolo, corrección de Holm entre las 4:
| Familia | Qué agrega | Datos públicos |
|---|---|---|
| Incentivo de refinanciar | tasa del préstamo menos tasa de mercado del mes | tasa hipotecaria mensual (Freddie Mac PMMS) |
| Macro regional rezagada | desempleo estatal con rezago | serie mensual por estado (BLS) |
| LTV actualizado | saldo sobre valor de la casa ajustado por precios del estado | índice de precios por estado (FHFA) |
| Burnout | meses con incentivo de refinanciar sin haber prepagado | derivada de la primera |
Riesgos: poca variación macro nacional en 2020-2025; moratorias al inicio; la fecha de publicación de cada serie manda sobre la fecha del dato.
<!-- criterios:F3 (generado por tools/criterios.py md; no editar a mano) -->
| ID | Tipo | Criterio | Estado |
|---|---|---|---|
| F3-01 | corrida | Tres series públicas cargadas con contrato (tasa de mercado, desempleo por estado, índice de precios por estado) | ✅ cumple |
| F3-02 | auto | Cada serie documenta fuente, licencia, fecha de descarga y la regla de rezago por fecha de publicación (el valor del mes t solo usa datos publicados antes de t) | ✅ cumple |
| F3-03 | corrida | La auditoría de corte T incluye las variables derivadas de series externas y pasa | ✅ cumple |
| F3-04 | corrida | Las 4 familias se evalúan con el mismo protocolo y p ajustados por Holm | ✅ cumple |
| F3-05 | corrida | Una familia se acepta solo si p ajustado < 0,05 y el delta supera el MDE; ninguna aceptada incumple esa regla | ✅ cumple |
| F3-06 | auto | Cada familia evaluada deja una tarjeta en la bitácora (con razón de negocio, resultado y código de razón si se rechaza) | ✅ cumple |
<!-- /criterios:F3 -->

### F4 · Agente y base de conocimiento (1-2 días)
El agente propone **solo dentro de familias aceptadas**, con tope de costo. Cada candidata evaluada deja una tarjeta (esquema del informe, sección 4.1) en la bitácora; pasa a tabla Delta cuando haya ~30. La búsqueda híbrida se difiere.
<!-- criterios:F4 (generado por tools/criterios.py md; no editar a mano) -->
| ID | Tipo | Criterio | Estado |
|---|---|---|---|
| F4-01 | auto | Existe el esquema JSON de la tarjeta de conocimiento y el validador lo aplica a toda la bitácora | ✅ cumple |
| F4-02 | auto | Cobertura 100 %: cada candidata evaluada tiene tarjeta (candidatas evaluadas = tarjetas) | ✅ cumple |
| F4-03 | manual | El agente propone solo dentro de familias aceptadas y la propuesta se revisa antes de gastar cómputo | ⏳ pendiente |
| F4-04 | auto | Tope de costo por ronda declarado: máximo de candidatas, entrenamientos y rondas sin aceptación | ✅ cumple |
<!-- /criterios:F4 -->

### F5 · Entrega
<!-- criterios:F5 (generado por tools/criterios.py md; no editar a mano) -->
| ID | Tipo | Criterio | Estado |
|---|---|---|---|
| F5-01 | manual | el solicitante revisa la web actualizada con el resultado final y sus preguntas pendientes quedan respondidas o anotadas | ⏳ pendiente |
| F5-02 | auto | Informe final con tabla de resultados, decisiones y límites, enlazado desde el índice del proyecto | ✅ cumple |
<!-- /criterios:F5 -->

## 5. Calendario hasta el 1-nov (vence el crédito de Azure)
| Día | Trabajo |
|---|---|
| 23-oct | F0 (A/A, bootstrap) y F1 (guarda, corte T) en paralelo |
| 24-oct | Ronda 2 en validación (F2-01/02); auditoría de etiqueta |
| 25-oct | Confirmación en test (F2-03/04) y actualizar valores por defecto (F2-05) |
| 26-27 oct | F3: cargar las 3 series y construir las 4 familias |
| 28-oct | F3: evaluación con Holm; decisiones por familia |
| 29-oct | F4 mínimo (tarjetas, tope de costo); **último día de cómputo** en Databricks |
| 30-31 oct | Exportar evidencias (G-06), informe final, web de resultados (F5) |

Si algo se atrasa, se recorta F4 primero (no cierra la brecha por sí sola), nunca F0/F1/F2.

## 6. Decisiones pendientes
| # | Decisión | Quién | Por defecto si no hay respuesta |
|---|---|---|---|
| 1 | Horizonte: `ever` o `point` | solicitante | **Resuelta (23-oct): `ever`**; `point` queda como sensibilidad en `docs/auditoria_etiqueta.md` |
| 2 | Nivel de falsos descubrimientos aceptable | Manu | 10 % |
| 3 | Aceptar series públicas externas en el modelo | Manu / solicitante | sí, con fecha de publicación |
| 4 | Invitar al solicitante al workspace | Manu (soporte de Microsoft) | solo la web con clave |

## 7. Riesgos
| Riesgo | Mitigación |
|---|---|
| Mejoras de validación que no pasan al test (la validación 2022 H2 tiene otra tasa de morosidad: base 0,62 contra 0,69) | Confirmar una sola vez en el test; reportar ambos |
| Optimizar al ruido (muchas pruebas, una gana por azar) | MDE de F0, Holm por lote, familias en vez de variables sueltas |
| El 0,72 del solicitante no es comparable (otros datos, otras variables) | Pedirle la lista de sus variables «ya construidas» y cargarlas con `features.extra` |
| Se acaba el crédito antes de terminar | Calendario con corte el 29-oct; exportación a archivos |
| Fuga que la guarda no ve | F1-01/02/03 con validación por mutación |

## 8. Cómo se usa esta spec
```
python3 tools/criterios.py verificar   # corre las verificaciones y guarda el estado
python3 tools/criterios.py estado      # tres números por fase
python3 tools/criterios.py firmar F1-06 --por Manu --nota "..."
python3 tools/criterios.py md          # actualiza las tablas de este documento
```
Revisar los criterios a la par: cada fase se cierra cuando todos sus criterios están en ✅ o se documenta por qué uno se descarta.
