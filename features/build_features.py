# Databricks notebook source
# MAGIC %md
# MAGIC # build_features
# MAGIC Genera `gold.features` (una fila por préstamo y mes) **solo con información hasta ese mes**: variables estáticas, estado actual, rezagos y ventanas hacia atrás.
# MAGIC La lista completa sale de `config/defaults.json` → `features` (+ `overrides`). Las variables nuevas (p. ej. las que proponga el agente) se agregan en `features.extra`
# MAGIC como `{name, sql}`, sin tocar código. Se rechaza cualquier variable que dependa de las columnas `malo_peor_mes_*` (miran el futuro).

# COMMAND ----------
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))
import guarda
import pf_common as pf

dbutils.widgets.text("run_id", "manual")
run_id = dbutils.widgets.get("run_id")
cfg = pf.load_config(dbutils)
C, F, T, K = pf.CATALOG, cfg["features"], cfg["tables"], cfg["columns"]
loan, mes, idx, dq = K["loan"], K["month"], K["month_idx"], K["dq"]
pf.log_event(spark, run_id, "build_features", "started")

with open(os.path.join(os.getcwd(), "..", "contracts", "panel_es.json")) as f:
    prohibidas = set(json.load(f)["forbidden_as_features"])

w = f"PARTITION BY {loan} ORDER BY {idx}"
cols = []  # (alias, expresión)
for c in F["static_numeric"] + F["static_categorical"] + F["current"]:
    cols.append((c, c))
for c, ks in F["lags"].items():
    cols += [(f"{c}_lag{k}", f"lag({c}, {k}) OVER ({w})") for k in ks]
for c, ks in F["pct_change"].items():
    cols += [(f"{c}_cambio_{k}m", f"{c} / nullif(lag({c}, {k}) OVER ({w}), 0) - 1") for k in ks]
for c, ops in F["windows"].items():
    for op, ks in ops.items():
        for k in ks:
            marco = f"{w} ROWS BETWEEN {k - 1} PRECEDING AND CURRENT ROW"
            expr = {"max": f"max({c}) OVER ({marco})", "min": f"min({c}) OVER ({marco})", "avg": f"avg({c}) OVER ({marco})",
                    "count_ge1": f"sum(CASE WHEN {c} >= 1 THEN 1 ELSE 0 END) OVER ({marco})"}[op]
            cols.append((f"{c}_{op}_{k}m", expr))
# familias con información nueva (cruces a series externas «as-of»); se activan por config: features.familias.<f>.activa
joins, ext_cols, ext_vars, derivadas_fam = guarda.familias_activas(F, C)
cols += [(v, v) for v in ext_vars]
cols += [(d["name"], d["sql"]) for d in F["derived"] + F["extra"]] + derivadas_fam
cols = [(a, e) for a, e in cols if a not in F["exclude"]]

# guarda contra fuga: ninguna expresión puede usar el futuro (reglas en guarda.py, validadas por mutación en tests/test_guarda.py)
for a, e in cols:
    motivos = guarda.revisar(e, prohibidas, mes, idx)
    if motivos:
        pf.log_event(spark, run_id, "build_features", "failed", None, f"variable {a} usa el futuro: {motivos}")
        raise Exception(f"La variable {a} usa información del futuro ({'; '.join(motivos)}): no se permite")
nombres = [a for a, _ in cols]
assert len(nombres) == len(set(nombres)), "nombres de variables repetidos"

# COMMAND ----------
sel = ",\n  ".join(f"{e} AS {a}" for a, e in cols)
fuente = f"(SELECT p.*, {', '.join(ext_cols)} FROM {C}.{T['panel']} p {' '.join(joins)})" if joins else f"{C}.{T['panel']}"
df = spark.sql(f"SELECT {loan}, {mes}, {idx},\n  {sel}\nFROM {fuente}")
df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{C}.{T['features']}")
n = spark.table(f"{C}.{T['features']}").count()
if joins:  # un cruce externo nunca puede multiplicar ni perder filas del panel
    n_panel = spark.table(f"{C}.{T['panel']}").count()
    assert n == n_panel, f"los cruces externos cambiaron el número de filas: {n} vs {n_panel}"
pf.record_quality(spark, run_id, "gold", [(f"{len(nombres)} variables sin uso del futuro", "fuga", "blocking", len(nombres), 0, "ok")])
pf.log_event(spark, run_id, "build_features", "succeeded", n, f"{len(nombres)} variables: " + ", ".join(nombres)[:1500])
print(n, "filas;", len(nombres), "variables")
