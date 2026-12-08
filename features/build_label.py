# Databricks notebook source
# MAGIC %md
# MAGIC # build_label
# MAGIC Construye `gold.labels` (una fila por préstamo y mes etiquetable). Todo sale de `config/defaults.json` → `label` (+ parámetro `overrides`):
# MAGIC umbral de atraso, horizonte en meses, modo (`point` / `ever`) y política de censura. Cambiar la definición no requiere tocar código.

# COMMAND ----------
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))
import pf_common as pf

dbutils.widgets.text("run_id", "manual")
run_id = dbutils.widgets.get("run_id")
cfg = pf.load_config(dbutils)
C, L, T, K = pf.CATALOG, cfg["label"], cfg["tables"], cfg["columns"]
loan, mes, idx, dq = K["loan"], K["month"], K["month_idx"], K["dq"]
h, thr, tthr = int(L["horizon"]), int(L["threshold"]), int(L["terminal_threshold"])
assert L["mode"] in ("point", "ever"), L["mode"]
assert L["censoring"] in ("drop", "terminal_delinquent_as_bad"), L["censoring"]
pf.log_event(spark, run_id, "build_label", "started", None, json.dumps(L))

# COMMAND ----------
w = f"PARTITION BY {loan} ORDER BY {idx}"
valor = f"lead({dq}, {h}) OVER ({w})" if L["mode"] == "point" else f"max({dq}) OVER ({w} ROWS BETWEEN 1 FOLLOWING AND {h} FOLLOWING)"
terminal = (f"WHEN last_idx < panel_max AND last_idx - {idx} < {h} AND last_dq >= {tthr} THEN 1"
            if L["censoring"] == "terminal_delinquent_as_bad" else "")
sql = f"""
WITH base AS (
  SELECT {loan}, {mes}, {idx}, {dq},
         {valor} AS futuro,
         max({idx}) OVER (PARTITION BY {loan}) AS last_idx,
         last_value({dq}) OVER ({w} ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS last_dq,
         max({idx}) OVER () AS panel_max
  FROM {C}.{T['panel']}
)
SELECT {loan}, {mes}, {idx},
       CASE WHEN last_idx - {idx} >= {h} THEN CAST(futuro >= {thr} AS INT) {terminal} END AS label,
       CASE WHEN last_idx - {idx} >= {h} THEN 'observado' WHEN last_idx < panel_max AND last_idx - {idx} < {h} AND last_dq >= {tthr} THEN 'terminal_atrasado' END AS origen
FROM base
"""
df = spark.sql(sql).filter("label IS NOT NULL")
df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{C}.{T['labels']}")

# COMMAND ----------
res = spark.sql(f"SELECT origen, count(*) n, sum(label) pos, round(100*avg(label),3) pct FROM {C}.{T['labels']} GROUP BY origen ORDER BY origen").collect()
tot = spark.table(f"{C}.{T['labels']}").count()
pos = sum(r["pos"] for r in res)
detalle = "; ".join(f"{r['origen']}: {r['n']} filas, {r['pct']} % positivos" for r in res)
reglas = [("hay filas etiquetadas", "completitud", "blocking", 1, 0 if tot > 0 else 1, "ok" if tot > 0 else "fallo"),
          (f"etiqueta (modo {L['mode']}, umbral {thr}, horizonte {h}, censura {L['censoring']}): {detalle}", "cobertura", "warn", tot, 0, "ok")]
pf.record_quality(spark, run_id, "gold", reglas)
if tot == 0:
    pf.log_event(spark, run_id, "build_label", "failed", 0, "sin filas etiquetables")
    raise Exception("La etiqueta no produjo filas: revisar horizonte y datos")
pf.log_event(spark, run_id, "build_label", "succeeded", tot, f"positivos={pos} ({100*pos/tot:.3f} %); {detalle}")
print(tot, "filas etiquetadas;", detalle)
