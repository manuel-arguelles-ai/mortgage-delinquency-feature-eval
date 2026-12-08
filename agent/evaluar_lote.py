#!/usr/bin/env python3
"""Opción A del agente de feature engineering: evalúa un lote de variables candidatas y deja el resultado en la bitácora.

Uso:
  python3 agent/evaluar_lote.py agent/candidatos/lote_01.json                 # valida, corre en Databricks y compara
  python3 agent/evaluar_lote.py agent/candidatos/lote_01.json --solo-leer     # no corre; compara con lo ya ejecutado
  python3 agent/evaluar_lote.py agent/candidatos/lote_01.json --semillas 42,1,2

Comparación: mismo split y misma etiqueta (config/defaults.json + label.mode), solo cambia features.extra.
Referencia: tablas gold.model_metrics_sem_todos_<semilla> (y gold.model_metrics_ever para la semilla 42).
Criterio: ACEPTADO si la diferencia media del Gini en clientes al día supera 2 errores estándar (semillas pareadas); EMPEORA si cae más de 2; si no, SIN EVIDENCIA.
"""
import argparse
import json
import math
import os
import re
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "tools"))
sys.path.insert(0, str(R))
import guarda  # noqa: E402
from dbsql import run as sql  # noqa: E402

CFG = json.load(open(R / "config/defaults.json"))
PROHIBIDAS = set(json.load(open(R / "contracts/panel_es.json"))["forbidden_as_features"])
POBLACION = os.environ.get("POBLACION", "al_dia")
BITACORA = R / "agent/bitacora.jsonl"


def validar(cands):
    """Mismas guardas que build_features, pero antes de gastar cómputo."""
    base = set(CFG["features"]["static_numeric"] + CFG["features"]["static_categorical"] + CFG["features"]["current"])
    nombres = [c["name"] for c in cands]
    assert len(nombres) == len(set(nombres)), "nombres repetidos en el lote"
    for c in cands:
        assert re.fullmatch(r"[a-z][a-z0-9_]*", c["name"]), f"nombre inválido: {c['name']}"
        assert c["name"] not in base, f"{c['name']} ya existe como variable base"
        motivos = guarda.revisar(c["sql"], PROHIBIDAS, CFG["columns"]["month"], CFG["columns"]["month_idx"])
        if motivos:
            raise SystemExit(f"RECHAZADA {c['name']}: {'; '.join(motivos)}")
        assert c.get("razon"), f"{c['name']}: falta la razón de negocio"


BOOTSTRAP = 0  # n > 0: IC95 por bootstrap de préstamos del Gini en clientes al día (lo calcula train.py)


def overrides(lote, cands, semilla):
    extra = {"evaluation": {"bootstrap": {"n": BOOTSTRAP, "seed": 7, "subsets": ["al_dia"]}}} if BOOTSTRAP else {}
    return {**extra,
        "label": {"mode": "ever"},
        "split": {"sample_seed": semilla},
        "features": {"extra": [{"name": c["name"], "sql": c["sql"]} for c in cands]},
        "tables": {"labels": "gold.labels_ever", "features": f"gold.features_{lote}",
                   "metrics": f"gold.model_metrics_{lote}_s{semilla}", "importance": f"gold.feature_importance_{lote}_s{semilla}"},
    }


def parametro_cli(o):
    """--params de la CLI lee CSV: se cita el par completo y se doblan las comillas internas."""
    return '"overrides=' + json.dumps(o, separators=(", ", ": ")).replace('"', '""') + '"'


def correr(lote, cands, semillas):
    env = dict(os.environ, DATABRICKS_BUNDLE_ENGINE="direct")
    for i, s in enumerate(semillas):
        tareas = "build_features,train" if i == 0 else "train"  # las variables no dependen de la semilla
        print(f"== {lote} semilla {s}: {tareas}", flush=True)
        r = subprocess.run(["databricks", "bundle", "run", "pf_feat_pipeline", "-p", "DEFAULT", "--only", tareas,
                            "--params", parametro_cli(overrides(lote, cands, s))], cwd=R, env=env, capture_output=True, text=True)
        if "TERMINATED SUCCESS" not in r.stdout + r.stderr:
            raise SystemExit(f"falló la semilla {s}:\n{(r.stdout + r.stderr)[-1500:]}")


def gini(tabla):
    f = sql(f"SELECT subconjuntos FROM pffeat.{tabla} ORDER BY logged_at DESC LIMIT 1", show=False)
    return json.loads(f[0][0])[POBLACION]["gini"]


def tabla_base(s):
    return "gold.model_metrics_ever" if s == 42 else f"gold.model_metrics_sem_todos_{s}"


def comparar(lote, cands, semillas):
    pares = []
    for s in semillas:
        try:
            pares.append((s, gini(tabla_base(s)), gini(f"gold.model_metrics_{lote}_s{s}")))
        except Exception as e:  # semilla sin referencia o sin corrida del lote
            print(f"semilla {s} omitida: {str(e)[:90]}")
    assert len(pares) >= 2, "se necesitan al menos 2 semillas con referencia y lote"
    b, c = [p[1] for p in pares], [p[2] for p in pares]
    d = [y - x for x, y in zip(b, c)]
    se = st.stdev(d) / math.sqrt(len(d))
    media = st.mean(d)
    decision = "ACEPTADO" if media > 2 * se else ("EMPEORA" if media < -2 * se else "SIN EVIDENCIA")
    imp = {}
    for s in semillas:
        try:
            for v, x in sql(f"SELECT variable, importancia FROM pffeat.gold.feature_importance_{lote}_s{s}", show=False):
                imp.setdefault(v, []).append(float(x))
        except Exception:
            pass
    ic = []
    for s_ in semillas:
        try:
            sub = json.loads(sql(f"SELECT subconjuntos FROM pffeat.gold.model_metrics_{lote}_s{s_} ORDER BY logged_at DESC LIMIT 1", show=False)[0][0])
            if "gini_ic95" in sub["al_dia"]:
                ic.append(sub["al_dia"]["gini_ic95"])
        except Exception:
            pass
    nuevas = {c_["name"]: st.mean(imp[c_["name"]]) for c_ in cands if c_["name"] in imp}
    return {"lote": lote, "fecha": time.strftime("%Y-%m-%d %H:%M"), "poblacion": POBLACION, "semillas": [p[0] for p in pares],
            "gini_base": [round(x, 4) for x in b], "gini_lote": [round(x, 4) for x in c],
            "ic95_bootstrap_prestamos_promedio": [round(st.mean(x[0] for x in ic), 4), round(st.mean(x[1] for x in ic), 4)] if ic else None,
            "delta_medio": round(media, 4), "error_estandar": round(se, 4), "decision": decision,
            "importancia_candidatas": {k: round(v, 4) for k, v in sorted(nuevas.items(), key=lambda kv: -kv[1])},
            "candidatas": [{"name": x["name"], "familia": x["familia"], "razon": x["razon"], "sql": x["sql"]} for x in cands]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("lote_json")
    ap.add_argument("--semillas", default="42,1,2,3,4")
    ap.add_argument("--solo-leer", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=0, help="réplicas de bootstrap por préstamo para el IC95 (0 = no)")
    a = ap.parse_args()
    d = json.load(open(a.lote_json))
    lote, cands = d["lote"], d["candidatas"]
    semillas = [int(x) for x in a.semillas.split(",")]
    BOOTSTRAP = a.bootstrap
    validar(cands)
    print(f"{len(cands)} candidatas validadas (sin uso del futuro)")
    if not a.solo_leer:
        correr(lote, cands, semillas)
    res = comparar(lote, cands, semillas)
    with open(BITACORA, "a") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "candidatas"}, ensure_ascii=False, indent=1))
