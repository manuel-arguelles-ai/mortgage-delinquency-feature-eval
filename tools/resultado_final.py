#!/usr/bin/env python3
"""Cierre: lee la ronda `fin` (test), publica pffeat.gold.resultado_final, escribe docs/resultado_final.md, registra las consultas
al test y exporta las evidencias a evidencias/ (antes de que venza el crédito de Azure).

  .venv/bin/python tools/resultado_final.py
"""
import csv
import json
import math
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

from scipy import stats

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "tools"))
from dbsql import run  # noqa: E402

d = json.load(open(R / "tools/barridos/fin.json"))
BASE_ORIGINAL, BASE_SD = 0.6935, 0.016  # línea base original, 5 semillas (docs/historial.json H-01)


def leer(cfg, s):
    f = run(f"SELECT auc, pr_auc, subconjuntos FROM pffeat.gold.model_metrics_{d['ronda']}_{cfg}_s{s} ORDER BY logged_at DESC LIMIT 1", show=False)[0]
    sub = json.loads(f[2])
    a = sub["al_dia"]
    lo, hi = a.get("gini_ic95", [None, None])
    return {"gini": a["gini"], "pr": a["pr_auc"], "lo": lo, "hi": hi, "global": sub.get("_global", {}).get("gini"), "arboles": sub.get("_global", {}).get("arboles_usados")}


nombres = [c["nombre"] for c in d["configuraciones"]]
datos = {n: {s: leer(n, s) for s in d["semillas"]} for n in nombres}
fin = datos["final"]
filas = ",\n".join(f"({s}, {fin[s]['gini']}, {fin[s]['lo']}, {fin[s]['hi']}, {fin[s]['global']}, {fin[s]['pr']})" for s in d["semillas"])
run(f"CREATE OR REPLACE TABLE pffeat.gold.resultado_final AS SELECT * FROM VALUES {filas} AS t(semilla, gini_al_dia, ic95_lo, ic95_hi, gini_global, pr_auc_al_dia)", show=False)


def resumen(n):
    g = [datos[n][s]["gini"] for s in d["semillas"]]
    t = stats.t.ppf(0.975, len(g) - 1)
    m, sd = st.mean(g), st.stdev(g)
    return m, sd, (m - t * sd / math.sqrt(len(g)), m + t * sd / math.sqrt(len(g))), st.mean(datos[n][s]["lo"] for s in d["semillas"]), st.mean(datos[n][s]["hi"] for s in d["semillas"])


m, sd, ic_m, blo, bhi = resumen("final")
meta = 0.72
lineas = [f"| Línea base original (30 % de préstamos, depth 5, spw ~90) | {BASE_ORIGINAL:.4f} | {BASE_SD:.4f} | — | — |"]
for n in nombres:
    mm, ss, ic, lo, hi = resumen(n)
    lineas.append(f"| {d['configuraciones'][nombres.index(n)]['descripcion']} | {mm:.4f} | {ss:.4f} | {ic[0]:.4f} a {ic[1]:.4f} | {lo:.4f} a {hi:.4f} |")
dif_prep = ""
def par(a, b):
    dif = [datos[b][s]["gini"] - datos[a][s]["gini"] for s in d["semillas"]]
    t = stats.ttest_1samp(dif, 0.0)
    return st.mean(dif), st.stdev(dif) / math.sqrt(len(dif)), t.pvalue
if {"sin_familias", "sin_2020", "final"} <= set(nombres):
    a1, e1, p1 = par("sin_familias", "sin_2020")
    a2, e2, p2 = par("sin_2020", "final")
    dif_prep = (f"\n\n**Descomposición pareada en el test ({len(d['semillas'])} semillas):**\n"
                f"- Excluir 2020 del entrenamiento (moratorias): **{a1:+.4f}** (error estándar {e1:.4f}, p = {p1:.3f}). Confirma lo visto en validación (split B: +0,0285).\n"
                f"- Añadir la familia `ltv` (aceptada en validación con +0,0058): **{a2:+.4f}** (error estándar {e2:.4f}, p = {p2:.3f}). "
                f"**No se confirma en el test**: no aporta un efecto medible sobre el modelo sin ella. Por parsimonia convendría dejarla fuera; no se cambió la configuración final con este dato (decidir con el test sería reutilizar el holdout).")
mejora_modelo = (resumen("sin_familias")[0] if "sin_familias" in nombres else m) - BASE_ORIGINAL  # solo el cambio de modelo, entrenando 2020-2022
llego = m >= meta
fams = run("SELECT familia, round(delta_gini,4), round(p_ajustado,4), aceptada FROM pffeat.gold.familias_resultado ORDER BY delta_gini DESC", show=False)
fams += run("SELECT familia || ' (lote 2)', round(delta_gini,4), round(p_ajustado,4), aceptada FROM pffeat.gold.familias_refinadas ORDER BY delta_gini DESC", show=False)
tabla_fam = "\n".join(f"| {a} | {b} | {c} | {'sí' if str(e).lower() == 'true' else 'no'} |" for a, b, c, e in fams)
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=R, capture_output=True, text=True).stdout.strip()

txt = f"""# Resultado final

Generado el {time.strftime('%Y-%m-%d %H:%M')} por `tools/resultado_final.py` (commit `{commit}`). Test 2024, etiqueta `ever` (moroso = 2 cuotas en algún mes de los 12 siguientes), **clientes al día**, 5 semillas pareadas.

## Resultado
**Gini medio de la configuración final: {m:.4f}** (desviación entre semillas {sd:.4f}; IC95 de la media entre semillas {ic_m[0]:.4f} a {ic_m[1]:.4f}; IC95 por bootstrap de préstamos, promedio de las semillas: {blo:.4f} a {bhi:.4f}).
Meta del solicitante (Gini 0,72): **{'alcanzada en media' if llego else 'no alcanzada'}** ({m - meta:+.4f}). {'Ojo: el IC95 por bootstrap de préstamos (la incertidumbre del conjunto de prueba) incluye valores por debajo de 0,72, así que la meta se alcanza en media, no con certeza.' if llego and blo < meta else ''} Mejora total sobre la línea base original: **{m - BASE_ORIGINAL:+.4f}**.{dif_prep}

| Configuración | Gini medio | Desviación | IC95 de la media (entre semillas) | IC95 bootstrap de préstamos (promedio) |
|---|---|---|---|---|
{chr(10).join(lineas)}

El lote 2 itera sobre el diagnóstico (refi, macro y burnout usan el nivel de la tasa o del desempleo, que cambia de régimen entre entrenamiento y prueba): `macro_rel` usa desviaciones respecto al promedio nacional del mismo mes y `ltv_mas` extiende la familia aceptada; `ltv_mas` se compara contra `ltv`. Ninguna se acepta.

La mejora por el solo cambio de modelo (sin variables nuevas y entrenando 2020-2022) frente a la base original es **{mejora_modelo:+.4f}**: es la mayor parte del avance.

## Familias de variables nuevas (evaluadas en validación; Holm entre 4 en el lote 1 y entre las 6 pruebas en el lote 2)
| Familia | Delta Gini | p ajustado | Aceptada |
|---|---|---|---|
{tabla_fam}

Detalle de la medición en `docs/medicion.md`; auditoría de etiqueta en `docs/auditoria_etiqueta.md`; guardas validadas por mutación en `tests/`.

## Consultas al test (desde la spec)
Registro en `docs/holdout_log.jsonl`; límite 3. Consultas previas a la spec (línea base, lote 01, «todos frente a al día») contaminan el test para decisiones antiguas; las decisiones de esta spec se tomaron en validación.

## Límites
- Un solo conjunto de prueba (2024) y 5 semillas; el IC95 entre semillas con 5 réplicas es ancho.
- Las series externas usan la última versión publicada, no la de tiempo real (revisiones no reconstruibles).
- La definición de horizonte se confirmó de palabra con el solicitante («próximos 12 meses»); no vimos su código ni su lista de variables, así que la comparación con el 0,72 del solicitante es de la misma definición declarada, no verificada.
- Las mejoras del modelo se eligieron en validación (otra época, otra tasa de morosidad) y se confirmaron en el test.
- No se evaluó el costo de producción ni la estabilidad más allá de 2024.
"""
(R / "docs/resultado_final.md").write_text(txt)

# registro de consultas al test
log = R / "docs/holdout_log.jsonl"
previas = [
    {"fecha": "2026-10-22", "desde_spec": False, "que": "línea base, 1 semilla (42) y comparación punto frente a ever"},
    {"fecha": "2026-10-23", "desde_spec": False, "que": "lote 01 de 13 variables (5 semillas) y «todos frente a solo clientes al día» (5 semillas)"},
]
existentes = [json.loads(l) for l in open(log)] if log.exists() else []
ya = {x["que"] for x in existentes}
nuevas = [x for x in previas if x["que"] not in ya]
for n in nombres:
    if f"ronda fin / {n}: {d['configuraciones'][nombres.index(n)]['descripcion']} (5 semillas)" in ya:
        continue
    nuevas.append({"fecha": time.strftime("%Y-%m-%d"), "desde_spec": True, "que": f"ronda fin / {n}: {d['configuraciones'][nombres.index(n)]['descripcion']} (5 semillas)", "commit": commit})
with open(log, "a") as f:
    for x in nuevas:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")

# evidencias fuera de Azure
(R / "evidencias").mkdir(exist_ok=True)
for t in ["gold.resultado_final", "gold.familias_resultado", "gold.familias_refinadas", "gold.aa_placebo", "gold.auditoria_corte_t", "gold.censura_resultados"]:
    try:
        filas = run(f"SELECT * FROM pffeat.{t}", show=False)
        cols = [c[0] for c in run(f"DESCRIBE pffeat.{t}", show=False)]
        with open(R / f"evidencias/{t.split('.')[1]}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows(filas)
    except Exception as e:
        print("sin exportar", t, str(e)[:80])
# resumen de todas las rondas (una fila por configuración)
from barrido_modelo import comparar  # noqa: E402
with open(R / "evidencias/rondas_resumen.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["ronda", "config", "semillas", "gini_al_dia", "pr_auc", "delta_vs_referencia", "error_estandar", "veredicto", "descripcion"])
    for j in sorted((R / "tools/barridos").glob("*.json")):
        dj = json.load(open(j))
        if "configuraciones" not in dj:
            continue
        try:
            for x in comparar(dj):
                if "nota" not in x:
                    w.writerow([dj["ronda"], x["config"], x["semillas"], x["gini"], x["pr_auc"], x["delta_vs_base"], x["ee"], x["veredicto"], x["descripcion"]])
        except Exception as e:
            print("sin resumir", j.name, str(e)[:60])
for a_ in ("tarjetas.jsonl", "bitacora.jsonl"):
    (R / "evidencias" / a_).write_text((R / "agent" / a_).read_text())
print(txt)
