# Medición del ruido (F0)

Generado el 2026-10-23 03:51 por `tools/medicion_resultado.py`. Contexto: split de **validación**, configuración vigente del modelo, clientes al día, etiqueta `ever`.

## Prueba A/A
Base contra base más una variable **placebo** (ruido determinista por préstamo y mes, sin relación con la etiqueta), 10 semillas pareadas. Lo esperado: diferencia media ≈ 0.

| Medida | Valor |
|---|---|
| Diferencia media (placebo − base) | -0.0009 (error estándar 0.0012) |
| σ de la diferencia pareada (σ_d) | **0.0039** |
| σ del Gini entre semillas (base, varían muestra y modelo a la vez) | 0.0101 |
| Correlación pareada implícita ρ | 0.92 |

## Efecto mínimo detectable (MDE)
Con α = 0,05 a dos colas y potencia 80 % (aproximación normal, MDE = 2,8·σ_d/√n):

| Semillas pareadas | MDE del Gini |
|---|---|
| 3 | 0.0063 |
| 5 | **0.0049** |
| 10 | 0.0035 |

Para detectar **+0,004** harían falta ≈ 8 réplicas pareadas; para detectar **+0,010**, ≈ 2. Por eso se prueban familias de variables (efecto esperado mayor) y no variables sueltas.

## Qué varianza domina (split fijo frente a split variable)
- Muestra de préstamos fija (split fijo), varía solo la semilla del modelo: σ = **0.0023** (5 corridas).
- Varían muestra y modelo a la vez: σ = **0.0101** (10 corridas).
- Domina: **la muestra de préstamos (datos)**.

Lectura: si la varianza de datos domina, fijar el split baja el ruido pero la conclusión queda condicionada a esa muestra; por eso se acompaña de IC95 por bootstrap de préstamos en los resultados finales.

## Límites
- σ_d se midió con una variable placebo, que no toca el mecanismo de una variable real (una variable útil cambia más el modelo); es un piso de ruido, no un techo.
- Es una aproximación normal con pocas réplicas; el MDE tiene su propia incertidumbre.
