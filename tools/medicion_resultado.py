#!/usr/bin/env python3
"""F0: convierte las rondas `aa` (base vs placebo, 10 semillas) y `sf` (muestra fija, varía solo la semilla del modelo) en
  - pffeat.gold.aa_placebo (una fila por réplica)
  - docs/medicion.md (σ, efecto mínimo detectable, qué varianza domina)

  .venv/bin/python tools/medicion_resultado.py tools/barridos/aa.json tools/barridos/sf.json
"""
import json
import math
import statistics as st
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "tools"))
from barrido_modelo import medidas  # noqa: E402
from dbsql import run  # noqa: E402

aa, sf = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
b = {s: medidas(aa, "base", s)[0] for s in aa["semillas"]}
p = {s: medidas(aa, "placebo", s)[0] for s in aa["semillas"]}
d = [p[s] - b[s] for s in aa["semillas"]]
fijo = [medidas(sf, "muestra_fija", s)[0] for s in sf["semillas"]]
sd_total, sd_d, sd_modelo = st.stdev(b.values()), st.stdev(d), st.stdev(fijo)
media_d = st.mean(d)
ee_media_d = sd_d / math.sqrt(len(d))
rho = 1 - sd_d ** 2 / (2 * sd_total ** 2)  # correlación pareada implícita
z = 1.96 + 0.84  # alfa 0,05 a dos colas y potencia 80 %
mde = {n: z * sd_d / math.sqrt(n) for n in (3, 5, 10)}
n_para_004 = math.ceil((z * sd_d / 0.004) ** 2)
n_para_010 = math.ceil((z * sd_d / 0.010) ** 2)
domina = "la muestra de préstamos (datos)" if sd_total > 1.5 * sd_modelo else ("la semilla del modelo" if sd_modelo > 1.5 * sd_total else "ambas por igual")

filas = ",\n".join(f"({s}, {b[s]}, {p[s]}, {p[s] - b[s]})" for s in aa["semillas"])
run(f"CREATE OR REPLACE TABLE pffeat.gold.aa_placebo AS SELECT * FROM VALUES {filas} AS t(semilla, gini_base, gini_placebo, diferencia)", show=False)

txt = f"""# Medición del ruido (F0)

Generado el {time.strftime('%Y-%m-%d %H:%M')} por `tools/medicion_resultado.py`. Contexto: split de **validación**, configuración vigente del modelo, clientes al día, etiqueta `ever`.

## Prueba A/A
Base contra base más una variable **placebo** (ruido determinista por préstamo y mes, sin relación con la etiqueta), {len(d)} semillas pareadas. Lo esperado: diferencia media ≈ 0.

| Medida | Valor |
|---|---|
| Diferencia media (placebo − base) | {media_d:+.4f} (error estándar {ee_media_d:.4f}) |
| σ de la diferencia pareada (σ_d) | **{sd_d:.4f}** |
| σ del Gini entre semillas (base, varían muestra y modelo a la vez) | {sd_total:.4f} |
| Correlación pareada implícita ρ | {rho:.2f} |

## Efecto mínimo detectable (MDE)
Con α = 0,05 a dos colas y potencia 80 % (aproximación normal, MDE = 2,8·σ_d/√n):

| Semillas pareadas | MDE del Gini |
|---|---|
| 3 | {mde[3]:.4f} |
| 5 | **{mde[5]:.4f}** |
| 10 | {mde[10]:.4f} |

Para detectar **+0,004** harían falta ≈ {n_para_004} réplicas pareadas; para detectar **+0,010**, ≈ {n_para_010}. Por eso se prueban familias de variables (efecto esperado mayor) y no variables sueltas.

## Qué varianza domina (split fijo frente a split variable)
- Muestra de préstamos fija (split fijo), varía solo la semilla del modelo: σ = **{sd_modelo:.4f}** ({len(fijo)} corridas).
- Varían muestra y modelo a la vez: σ = **{sd_total:.4f}** ({len(b)} corridas).
- Domina: **{domina}**.

Lectura: si la varianza de datos domina, fijar el split baja el ruido pero la conclusión queda condicionada a esa muestra; por eso se acompaña de IC95 por bootstrap de préstamos en los resultados finales.

## Límites
- σ_d se midió con una variable placebo, que no toca el mecanismo de una variable real (una variable útil cambia más el modelo); es un piso de ruido, no un techo.
- Es una aproximación normal con pocas réplicas; el MDE tiene su propia incertidumbre.
"""
(R / "docs/medicion.md").write_text(txt)
print(txt)
