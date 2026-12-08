#!/usr/bin/env python3
"""F1: convierte las rondas `cens`, `mor` y `pt` en pffeat.gold.censura_resultados y docs/auditoria_etiqueta.md.

  .venv/bin/python tools/auditoria_etiqueta.py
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


def ronda(n):
    return json.load(open(R / f"tools/barridos/{n}.json"))


def pares(d, a, b):
    xs = [(s, medidas(d, a, s)[0], medidas(d, b, s)[0]) for s in d["semillas"]]
    dif = [y - x for _, x, y in xs]
    return xs, st.mean(dif), (st.stdev(dif) / math.sqrt(len(dif)) if len(dif) > 1 else float("nan"))


cens, mor, pt = ronda("cens"), ronda("mor"), ronda("pt")
xs, dm, ee = pares(cens, "base", "terminal_malo")
filas = ",\n".join(f"({s}, {a}, {b}, {b - a})" for s, a, b in xs)
run(f"CREATE OR REPLACE TABLE pffeat.gold.censura_resultados AS SELECT * FROM VALUES {filas} AS t(semilla, gini_descarte, gini_terminal_malo, diferencia)", show=False)
pos = run("SELECT round(100*avg(label),3) FROM pffeat.gold.labels_ever", show=False)[0][0]
pos_c = run("SELECT round(100*avg(label),3), count(*) FROM pffeat.gold.labels_cens", show=False)[0]
n_ever = int(run("SELECT count(*) FROM pffeat.gold.labels_ever", show=False)[0][0])
xm, dmm, eem = pares(mor, "con_2020", "sin_2020")
xp, dpm, _ = pares(pt, "ever", "point")

def sig(d, e):
    return "supera 2 errores estándar" if abs(d) > 2 * e else "no se distingue del ruido (menos de 2 errores estándar)"

txt = f"""# Auditoría de etiqueta (F1)

Generado el {time.strftime('%Y-%m-%d %H:%M')} por `tools/auditoria_etiqueta.py`. Todo en clientes al día; configuración final del modelo; semillas pareadas.

## 1. Política de censura (préstamos que terminan antes del horizonte)
38 % de los préstamos terminan antes del fin del panel; entre ellos, 2,38 % tiene atraso >= 2 en su última fila (0,5 % entre los que siguen vivos). Con la política actual (**descarte**) esas filas no tienen etiqueta; con `terminal_delinquent_as_bad` se etiquetan como malas si ya estaban atrasadas.

| | Filas etiquetadas | % de positivos |
|---|---|---|
| Descarte (actual) | {n_ever:,} | {pos} % |
| terminal_delinquent_as_bad | {int(pos_c[1]):,} | {pos_c[0]} % |

Gini en validación ({len(xs)} semillas): delta medio **{dm:+.4f}** (error estándar {ee:.4f}): {sig(dm, ee)}.
Aviso: las dos etiquetas son poblaciones distintas, así que el delta no es una mejora del modelo sino un cambio de la pregunta. Sirve para saber cuánto cambia la dificultad.

## 2. Efecto de las moratorias de 2020-2021 (moratoria)
Split de desarrollo B (entrena 2020-01→2021-12, prueba 2023-01→2023-06), {len(xm)} semillas. Se compara entrenar **con** 2020 frente a **sin** 2020.
Gini con 2020: {st.mean(a for _, a, _ in xm):.4f}; sin 2020: {st.mean(b for _, _, b in xm):.4f}; delta medio **{dmm:+.4f}** (error estándar {eem:.4f}): {sig(dmm, eem)}.

## 3. Sensibilidad a la definición del horizonte
| Definición | Gini medio (validación, {len(xp)} semillas) |
|---|---|
| `ever`: en algún mes de t+1..t+12 | {st.mean(a for _, a, _ in xp):.4f} |
| `point`: exactamente en t+12 | {st.mean(b for _, _, b in xp):.4f} |
Son preguntas distintas; el delta ({dpm:+.4f}) solo informa la diferencia de dificultad. el solicitante confirmó «próximos 12 meses» (G-07): se usa `ever`.

## Límites
- Tres semillas en la moratoria y la sensibilidad: baja potencia.
- No se probó un hazard/supervivencia para el prepago (queda como futuro).
"""
(R / "docs/auditoria_etiqueta.md").write_text(txt)
print(txt)
