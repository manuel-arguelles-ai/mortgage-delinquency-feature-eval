#!/usr/bin/env python3
"""Barrido de configuraciones del modelo con semillas pareadas.

Uso:
  python3 tools/barrido_modelo.py tools/barridos/ronda1.json             # corre y compara
  python3 tools/barrido_modelo.py tools/barridos/ronda1.json --solo-leer # solo compara lo ya ejecutado

El JSON define: nombre de la ronda, `split` (validación o test), semillas y una lista de configuraciones,
cada una con `overrides` parciales (se fusionan sobre config/defaults.json). La primera es la referencia ('base').
Reglas: se compara por semilla (pareado); un cambio solo cuenta si la diferencia media supera 2 errores estándar.
"""
import argparse
import json
import math
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "tools"))
from dbsql import run as sql  # noqa: E402

BITACORA = R / "tools/barridos/bitacora_modelo.jsonl"


def fusionar(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = fusionar(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def overrides(d, cfg, semilla):
    o = fusionar({"label": {"mode": "ever"}, "split": d.get("split", {})}, cfg.get("overrides", {}))
    if cfg.get("semilla_en") == "modelo":  # muestra de préstamos fija; varía solo la semilla del entrenamiento
        o["split"] = fusionar(o.get("split", {}), {"sample_seed": cfg.get("muestra_fija", 42)})
        o["model"] = fusionar(o.get("model", {}), {"random_state": semilla})
    else:
        o["split"] = fusionar(o.get("split", {}), {"sample_seed": semilla})
    tablas = {"labels": "gold.labels_ever", "features": "gold.features_ever"}
    tablas.update(d.get("tablas", {}))                      # tablas de toda la ronda (p. ej. otra etiqueta)
    tablas.update(cfg.get("overrides", {}).get("tables", {}))  # tablas de una configuración (p. ej. otras variables)
    tablas["metrics"] = f"gold.model_metrics_{d['ronda']}_{cfg['nombre']}_s{semilla}"
    tablas["importance"] = f"gold.feature_importance_{d['ronda']}_{cfg['nombre']}_s{semilla}"
    o["tables"] = tablas
    return o


def parametro_cli(o):
    return '"overrides=' + json.dumps(o, separators=(", ", ": ")).replace('"', '""') + '"'


def existe(tabla):
    try:
        sql(f"SELECT 1 FROM pffeat.{tabla} LIMIT 1", show=False)
        return True
    except Exception:
        return False


def preparar(d, env):
    """Pasos previos de la ronda (p. ej. construir otra etiqueta o otras variables); se omiten si su tabla `marca` ya existe."""
    for p in d.get("prepara", []):
        if existe(p["marca"]):
            continue
        print(f"== prepara {p['marca']} ({p['only']})", flush=True)
        r = subprocess.run(["databricks", "bundle", "run", "pf_feat_pipeline", "-p", "DEFAULT", "--only", p["only"],
                            "--params", parametro_cli(p["overrides"])], cwd=R, env=env, capture_output=True, text=True)
        if "TERMINATED SUCCESS" not in r.stdout + r.stderr:
            raise SystemExit(f"falló la preparación {p['marca']}:\n{(r.stdout + r.stderr)[-600:]}")


def correr(d):
    env = dict(os.environ, DATABRICKS_BUNDLE_ENGINE="direct")
    preparar(d, env)
    for s in d["semillas"]:
        for cfg in d["configuraciones"]:
            if existe(f"gold.model_metrics_{d['ronda']}_{cfg['nombre']}_s{s}"):
                continue  # ya corrida: permite reanudar
            print(f"== {d['ronda']} {cfg['nombre']} semilla {s}", flush=True)
            r = subprocess.run(["databricks", "bundle", "run", "pf_feat_pipeline", "-p", "DEFAULT", "--only", "train",
                                "--params", parametro_cli(overrides(d, cfg, s))], cwd=R, env=env, capture_output=True, text=True)
            if "TERMINATED SUCCESS" not in r.stdout + r.stderr:
                print(f"   FALLÓ: {(r.stdout + r.stderr)[-400:]}", flush=True)


def medidas(d, nombre, s):
    f = sql(f"SELECT gini, pr_auc, subconjuntos FROM pffeat.gold.model_metrics_{d['ronda']}_{nombre}_s{s} ORDER BY logged_at DESC LIMIT 1", show=False)[0]
    return json.loads(f[2])["al_dia"]["gini"], json.loads(f[2])["al_dia"]["pr_auc"]


def comparar(d):
    ref = d["configuraciones"][0]["nombre"]
    datos = {cfg["nombre"]: {} for cfg in d["configuraciones"]}

    def leer(par):
        n, s = par
        try:
            return n, s, medidas(d, n, s)
        except Exception:
            return n, s, None
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as ex:  # las consultas son independientes
        for n, s, m in ex.map(leer, [(c["nombre"], s) for c in d["configuraciones"] for s in d["semillas"]]):
            if m:
                datos[n][s] = m
    filas = []
    for cfg in d["configuraciones"]:
        n = cfg["nombre"]
        comunes = [s for s in datos[n] if s in datos[ref]]
        if len(comunes) < 2:
            filas.append({"config": n, "semillas": len(comunes), "nota": "faltan corridas"})
            continue
        g = [datos[n][s][0] for s in comunes]
        dif = [datos[n][s][0] - datos[ref][s][0] for s in comunes]
        se = st.stdev(dif) / math.sqrt(len(dif)) if n != ref else 0.0
        filas.append({"config": n, "semillas": len(comunes), "gini": round(st.mean(g), 4),
                      "pr_auc": round(st.mean(datos[n][s][1] for s in comunes), 4),
                      "delta_vs_base": round(st.mean(dif), 4), "ee": round(se, 4),
                      "veredicto": "-" if n == ref else ("MEJORA" if st.mean(dif) > 2 * se else ("EMPEORA" if st.mean(dif) < -2 * se else "sin evidencia")),
                      "descripcion": cfg.get("descripcion", "")})
    return filas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("barrido")
    ap.add_argument("--solo-leer", action="store_true")
    ap.add_argument("--semillas", default="", help="correr solo estas semillas (p. ej. 1,2) para repartir una ronda entre procesos; no compara")
    a = ap.parse_args()
    d = json.load(open(a.barrido))
    if a.semillas:
        correr(dict(d, semillas=[int(x) for x in a.semillas.split(",")]))
        raise SystemExit(0)
    if not a.solo_leer:
        correr(d)
    filas = comparar(d)
    print(f"\n{d['ronda']}  |  {d.get('titulo', '')}  |  semillas {d['semillas']}  |  split {d.get('split')}")
    print(f"{'config':<14}{'n':>3}{'gini_al_dia':>12}{'pr_auc':>9}{'delta':>9}{'ee':>8}  veredicto   descripción")
    for f in filas:
        if "nota" in f:
            print(f"{f['config']:<14}{f['semillas']:>3}  {f['nota']}")
        else:
            print(f"{f['config']:<14}{f['semillas']:>3}{f['gini']:>12}{f['pr_auc']:>9}{f['delta_vs_base']:>9}{f['ee']:>8}  {f['veredicto']:<13}{f['descripcion']}")
    with open(BITACORA, "a") as fh:
        fh.write(json.dumps({"fecha": time.strftime("%Y-%m-%d %H:%M"), "ronda": d["ronda"], "split": d.get("split"),
                             "semillas": d["semillas"], "filas": filas}, ensure_ascii=False) + "\n")
