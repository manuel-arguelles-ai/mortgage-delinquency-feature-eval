#!/usr/bin/env python3
"""Corre la prueba de corte T desplazado sobre las variables vigentes (y opcionalmente un lote) con el panel real (muestra de
préstamos) y publica el resultado en pffeat.gold.auditoria_corte_t.

  .venv/bin/python agent/auditar_variables.py [--lote agent/candidatos/lote_01.json] [--pct 2] [--T 202206,202306]
"""
import argparse
import json
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / "agent"))
sys.path.insert(0, str(R / "tools"))
import copy  # noqa: E402
import duckdb  # noqa: E402
sys.path.insert(0, str(R / "ingestion"))
import series_externas  # noqa: E402
import corte_t  # noqa: E402
import guarda  # noqa: E402
from dbsql import run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--panel", default=str(Path.home() / "Downloads/behavioral_panel_es.parquet"))
ap.add_argument("--pct", type=int, default=2)
ap.add_argument("--T", default="202205,202208,202311", help="meses de corte; a mitad de trimestre a propósito: con T en cierre de trimestre una fuga del HPI trimestral no se ve")
ap.add_argument("--lote", action="append", default=[])
ap.add_argument("--familia", default="panel")
ap.add_argument("--familias", default="", help="familias externas a auditar (refi,macro,ltv,burnout)")
ap.add_argument("--solo-lote", action="store_true", help="no auditar las 42 base (para evaluar una familia nueva)")
ap.add_argument("--tabla", default="gold.auditoria_corte_t")
ap.add_argument("--no-publicar", action="store_true")
a = ap.parse_args()

cfg = json.load(open(R / "config/defaults.json"))
fams = [f for f in a.familias.split(",") if f]
exprs = [] if (a.solo_lote or fams) else [(n, e, "panel") for n, e in guarda.expresiones_vigentes(cfg, R / "features/build_features.py")]
for f in a.lote:
    for c in json.load(open(f))["candidatas"]:
        exprs.append((c["name"], c["sql"], a.familia))
con = duckdb.connect()
con.execute(f"CREATE TABLE panel AS SELECT * FROM read_parquet('{a.panel}') WHERE hash(id_prestamo) % 100 < {a.pct}")
filas = con.execute("SELECT count(*), count(DISTINCT id_prestamo) FROM panel").fetchone()
print(f"muestra: {filas[0]:,} filas, {filas[1]:,} préstamos ({a.pct} %)", flush=True)
Ts = a.T.split(",")
res, fam = {}, {}
if exprs:
    vista = lambda T: "SELECT * FROM panel" + (f" WHERE mes <= '{T}'" if T else "")  # noqa: E731
    res.update(corte_t.auditar(con, [(n, e) for n, e, _ in exprs], Ts, vista))
    fam.update({n: f for n, _, f in exprs})
con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
for f in fams:  # cada familia externa: las series se RECONSTRUYEN con solo lo disponible hasta T
    c2 = copy.deepcopy(cfg)
    c2["features"]["familias"][f]["activa"] = True
    for otra in c2["features"]["familias"]:
        if otra != f and not otra.startswith("_"):
            c2["features"]["familias"][otra]["activa"] = False
    joins, ext_cols, ext_vars, derivadas = guarda.familias_activas(c2["features"], "memory")
    ex_f = [(v, v) for v in ext_vars] + derivadas

    def vista_f(T, joins=joins, ext_cols=ext_cols):
        for n, df in series_externas.construir(None if T is None else int(T)).items():
            con.register("df_tmp", df)
            con.execute(f"CREATE OR REPLACE TABLE bronze.{n} AS SELECT CAST(mes AS VARCHAR) AS mes, * EXCLUDE (mes, mes_dato) FROM df_tmp")
        restr = f" WHERE mes <= '{T}'" if T else ""
        return f"SELECT p.*, {', '.join(ext_cols)} FROM (SELECT * FROM panel{restr}) p {' '.join(joins)}"
    r = corte_t.auditar(con, ex_f, Ts, vista_f)
    res.update(r)
    fam.update({n: "externa:" + f for n, _ in ex_f})
    exprs += [(n, e, "externa:" + f) for n, e in ex_f]
print(f"{len(exprs)} variables auditadas", flush=True)
registros = []
for n, lst in res.items():
    for T, nf, mx in lst:
        registros.append((n, fam[n], T, nf, 0.0 if mx == 0 else float(mx), "ok" if mx <= 1e-9 else "fuga"))
malas = [r for r in registros if r[5] != "ok"]
print(f"{len(registros)} comprobaciones, {len(malas)} con fuga")
for r in malas:
    print("  FUGA:", r[:4], r[4])
if not a.no_publicar:
    vals = ",\n".join(f"('{n}','{f}','{T}',{nf},{'1e308' if mx == float('inf') else mx},'{ok}','{time.strftime('%Y-%m-%d %H:%M')}')" for n, f, T, nf, mx, ok in registros)
    cab = "variable, familia, T, filas_comparadas, max_abs_dif, resultado, fecha"
    existe = True
    try:
        run(f"SELECT 1 FROM pffeat.{a.tabla} LIMIT 1", show=False)
    except Exception:
        existe = False
    if not existe:
        run(f"CREATE TABLE pffeat.{a.tabla} (variable STRING, familia STRING, T STRING, filas_comparadas BIGINT, max_abs_dif DOUBLE, resultado STRING, fecha STRING)", show=False)
    nombres = ",".join(f"'{n}'" for n in res)
    run(f"DELETE FROM pffeat.{a.tabla} WHERE variable IN ({nombres})", show=False)
    run(f"INSERT INTO pffeat.{a.tabla} ({cab}) VALUES {vals}", show=False)
    print("publicado en pffeat." + a.tabla)
sys.exit(1 if malas else 0)
