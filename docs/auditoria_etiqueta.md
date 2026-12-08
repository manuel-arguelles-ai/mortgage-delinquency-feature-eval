# Auditoría de etiqueta (F1)

Generado el 2026-10-23 04:43 por `tools/auditoria_etiqueta.py`. Todo en clientes al día; configuración final del modelo; semillas pareadas.

## 1. Política de censura (préstamos que terminan antes del horizonte)
38 % de los préstamos terminan antes del fin del panel; entre ellos, 2,38 % tiene atraso >= 2 en su última fila (0,5 % entre los que siguen vivos). Con la política actual (**descarte**) esas filas no tienen etiqueta; con `terminal_delinquent_as_bad` se etiquetan como malas si ya estaban atrasadas.

| | Filas etiquetadas | % de positivos |
|---|---|---|
| Descarte (actual) | 8,294,180 | 1.929 % |
| terminal_delinquent_as_bad | 8,322,412 | 2.262 % |

Gini en validación (5 semillas): delta medio **+0.0004** (error estándar 0.0018): no se distingue del ruido (menos de 2 errores estándar).
Aviso: las dos etiquetas son poblaciones distintas, así que el delta no es una mejora del modelo sino un cambio de la pregunta. Sirve para saber cuánto cambia la dificultad.

## 2. Efecto de las moratorias de 2020-2021 (moratoria)
Split de desarrollo B (entrena 2020-01→2021-12, prueba 2023-01→2023-06), 3 semillas. Se compara entrenar **con** 2020 frente a **sin** 2020.
Gini con 2020: 0.7104; sin 2020: 0.7388; delta medio **+0.0285** (error estándar 0.0006): supera 2 errores estándar.

## 3. Sensibilidad a la definición del horizonte
| Definición | Gini medio (validación, 3 semillas) |
|---|---|
| `ever`: en algún mes de t+1..t+12 | 0.6623 |
| `point`: exactamente en t+12 | 0.6901 |
Son preguntas distintas; el delta (+0.0278) solo informa la diferencia de dificultad. el solicitante confirmó «próximos 12 meses» (G-07): se usa `ever`.

## Límites
- Tres semillas en la moratoria y la sensibilidad: baja potencia.
- No se probó un hazard/supervivencia para el prepago (queda como futuro).
