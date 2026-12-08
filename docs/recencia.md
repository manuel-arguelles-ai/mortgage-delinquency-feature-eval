# Recencia del entrenamiento y largo de la prueba (validación)

Ronda `rec` (`tools/barridos/rec.json`), 30 entrenamientos, 5 semillas pareadas, modelo final, 42 variables, clientes al día, etiqueta `ever`. No toca el test 2024: la prueba es 2023 (dev C: 2023-07→12; dev B: 2023-01→06 y 2023-01→12). Datos en `evidencias/recencia.json`.

## Pregunta
El entrenamiento termina en 2022-12 porque la etiqueta mira 12 meses y la prueba empieza en 2024-01 (`test_start >= train_end + horizonte`). ¿Cuánto se pierde por no usar datos más recientes?

## Resultado (prueba 2023-07→12, 5 semillas)
| Configuración | Entrena | Gini | Delta frente a `ref` | p |
|---|---|---|---|---|
| `viejo12` | 2020-07→2021-06 (12 m) | 0,7140 | −0,0100 (ee 0,0017) | 0,004 |
| `ref` | 2021-01→2021-12 (12 m) | 0,7240 | — | — |
| `rec12` | 2021-07→2022-06 (12 m) | 0,7316 | +0,0077 (ee 0,0010) | 0,002 |
| `rec18` | 2021-01→2022-06 (18 m) | 0,7326 | +0,0086 (ee 0,0013) | 0,003 |

- Con ventana de largo fijo (12 meses), cada 6 meses más reciente aporta del orden de +0,008 a +0,010 de Gini; todos superan el MDE (0,0049) y mantienen el signo en las 5 semillas.
- Añadir 6 meses de datos más antiguos a `rec12` (`rec18`) suma solo +0,0010: lo que importa es la cercanía, no el volumen.

## Largo de la prueba (entrena 2021-01→12)
| Prueba | Gini | IC95 bootstrap (ancho) |
|---|---|---|
| 6 meses (2023-01→06) | 0,7354 | 0,0469 |
| 12 meses (2023-01→12) | 0,7299 | 0,0428 |

Pasar de 12 a 6 meses de prueba ensancha el IC solo ~10 %: el ancho lo domina la cantidad de préstamos, no los meses. La diferencia de Gini entre las dos (−0,0055, p = 0,136) es de periodo, no de método.

## Qué implica
- Un modelo entrenado hasta 2023-06 y probado en 2024-07→12 probablemente rinda unos +0,008 más que el de 2022-12; en producción se reentrena con el último mes etiquetado, así que el 0,724 es conservador para ese uso.
- No está confirmado en el test: hacerlo gastaría consultas del holdout (presupuesto de 3 agotado).
- Límites: ventana de prueba de 6 meses, un solo periodo, MDE tomado de la prueba A/A del split A, y `viejo12` incluye 2020 (moratorias), lo que agranda su caída.
