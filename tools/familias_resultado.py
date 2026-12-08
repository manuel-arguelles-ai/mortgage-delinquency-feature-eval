#!/usr/bin/env python3
"""F3: evalúa cada familia como UNA hipótesis (mismas semillas pareadas que su referencia), corrige por Holm y publica la tabla.

  # lote 1: 4 familias contra la base, Holm entre las 4
  .venv/bin/python tools/familias_resultado.py tools/barridos/fam.json
  # lote 2 (iteración): se compara contra la referencia indicada y Holm cuenta TODAS las pruebas, las del lote 1 incluidas
  .venv/bin/python tools/familias_resultado.py tools/barridos/fam.json --fam ltv_mas:ltv,macro_rel:base \
        --tabla gold.familias_refinadas --holm-con gold.familias_resultado

Regla (spec F3-05): aceptada solo si p ajustado < 0,05 Y delta >= MDE (de la prueba A/A, pffeat.gold.aa_placebo).
"""
import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

from scipy import stats

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "tools"))
from barrido_modelo import medidas  # noqa: E402
from dbsql import run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("barrido")
ap.add_argument("--fam", default="", help="nombre:referencia,...  (por defecto todas contra 'base')")
ap.add_argument("--tabla", default="gold.familias_resultado")
ap.add_argument("--holm-con", default="", help="tabla con p-valores previos que también cuentan para la corrección")
a = ap.parse_args()

d = json.load(open(a.barrido))
cfg = json.load(open(R / "config/defaults.json"))
pares_fam = [x.split(":") if ":" in x else [x, "base"] for x in a.fam.split(",")] if a.fam else \
            [[c["nombre"], "base"] for c in d["configuraciones"] if c["nombre"] != "base"]
semillas = d["semillas"]
sd_d = float(run("SELECT stddev(diferencia) FROM pffeat.gold.aa_placebo", show=False)[0][0])
mde = 2.8 * sd_d / math.sqrt(len(semillas))
previos = [float(x[0]) for x in run(f"SELECT p_valor FROM pffeat.{a.holm_con}", show=False)] if a.holm_con else []

res = []
for f, ref in pares_fam:
    gf = {s: medidas(d, f, s)[0] for s in semillas}
    gr = {s: medidas(d, ref, s)[0] for s in semillas}
    dif = [gf[s] - gr[s] for s in semillas]
    res.append({"familia": f, "ref": ref, "delta": st.mean(dif), "ee": st.stdev(dif) / math.sqrt(len(dif)), "p": float(stats.ttest_1samp(dif, 0.0).pvalue), "difs": dif})
# Holm sobre todas las pruebas (las de este lote y las previas): p_aj(i) = max_{j<=i} (m - j + 1) * p(j), tope 1
todas = sorted([(r["p"], i) for i, r in enumerate(res)] + [(p, None) for p in previos], key=lambda x: x[0])
m, previo = len(todas), 0.0
for rango, (p, i) in enumerate(todas):
    previo = max(previo, min(1.0, (m - rango) * p))
    if i is not None:
        res[i]["p_aj"] = previo
for r in res:
    r["aceptada"] = bool(r["p_aj"] < 0.05 and r["delta"] >= mde)
    fam = cfg["features"]["familias"][r["familia"]]
    vars_ = [c for e in fam["externas"] if e.get("variable", True) for c in e["columnas"]] + [x["name"] for x in fam["derived"]]
    r["vars"], r["hip"] = ", ".join(vars_), fam["hipotesis"] + (f" [delta frente a {r['ref']}]" if r["ref"] != "base" else "")
    r["expr"] = json.dumps({x["name"]: x["sql"] for x in fam["derived"]}, ensure_ascii=False)


def q(x):
    return "'" + str(x).replace("'", "''") + "'"


filas = ",\n".join(f"({q(r['familia'])}, {q(r['hip'])}, {q(r['vars'])}, {r['delta']}, {r['ee']}, {mde}, {r['p']}, {r['p_aj']}, {str(r['aceptada']).lower()}, {len(semillas)}, {q(r['expr'])})" for r in res)
run(f"CREATE OR REPLACE TABLE pffeat.{a.tabla} AS SELECT * FROM VALUES {filas} AS t(familia, hipotesis, vars, delta_gini, ee, mde, p_valor, p_ajustado, aceptada, semillas, expresiones)", show=False)
print(f"MDE ({len(semillas)} semillas) = {mde:.4f}  (σ_d = {sd_d:.4f}); pruebas en la corrección de Holm: {m}")
for r in sorted(res, key=lambda r: -r["delta"]):
    print(f"{r['familia']:<10} vs {r['ref']:<5} delta {r['delta']:+.4f} ee {r['ee']:.4f}  p {r['p']:.4f}  p_holm {r['p_aj']:.4f}  {'ACEPTADA' if r['aceptada'] else 'no aceptada'}   por semilla: {[round(x, 4) for x in r['difs']]}")
