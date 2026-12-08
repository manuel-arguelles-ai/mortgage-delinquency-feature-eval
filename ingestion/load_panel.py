# Databricks notebook source
# MAGIC %md
# MAGIC # load_panel
# MAGIC Carga el panel de préstamos desde el volumen de aterrizaje a `bronze.panel_raw`. **Todo es parámetro**: cuando llegue el panel correcto
# MAGIC basta con subir el archivo y cambiar `panel_file` (y, si cambian los nombres de columnas, `contract` y `rename_json`); no hay que tocar código.
# MAGIC Se valida antes de escribir: columnas del contrato, llaves sin nulos, formato del mes y duplicados por (préstamo, mes).

# COMMAND ----------
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))
from pyspark.sql import functions as F

import pf_common as pf

W = dbutils.widgets
W.text("run_id", "manual")
W.text("panel_file", "panel/behavioral_panel_es.parquet")   # ruta dentro del volumen landing (archivo o carpeta)
W.text("file_format", "parquet")                            # parquet | csv | json
W.text("contract", "panel_es.json")                         # archivo de contracts/ con columnas requeridas, llave y formato de mes
W.text("rename_json", "{}")                                 # {"nombre_origen": "nombre_contrato"} si el panel nuevo usa otros nombres
W.text("loan_col", "")                                      # vacío = el del contrato
W.text("time_col", "")                                      # vacío = el del contrato
W.text("time_format", "")                                   # vacío = el del contrato; "none" para no validar
W.text("partition_col", "")                                 # vacío = time_col; "none" para no particionar
W.text("target_table", "bronze.panel_raw")
W.text("mode", "overwrite")                                 # overwrite | append
W.text("max_dup_pct", "0")                                  # % tolerado de duplicados (préstamo, mes)
P = {k: W.get(k) for k in ["run_id", "panel_file", "file_format", "contract", "rename_json", "loan_col", "time_col", "time_format",
                           "partition_col", "target_table", "mode", "max_dup_pct"]}
run_id = P["run_id"]
C = pf.CATALOG
pf.log_event(spark, run_id, "load_panel", "started", None, json.dumps({k: v for k, v in P.items() if k != "run_id"}))

with open(os.path.join(os.getcwd(), "..", "contracts", P["contract"])) as f:
    contract = json.load(f)
loan = P["loan_col"] or contract["loan_col"]
tcol = P["time_col"] or contract["time_col"]
tfmt = P["time_format"] or contract["time_format"]
part = tcol if not P["partition_col"] else (None if P["partition_col"] == "none" else P["partition_col"])
src = f"/Volumes/{C}/bronze/landing/{P['panel_file']}"
target = f"{C}.{P['target_table']}"

# COMMAND ----------
df = spark.read.format(P["file_format"]).load(src)
for a, b in json.loads(P["rename_json"]).items():
    df = df.withColumnRenamed(a, b)

faltan = [c for c in contract["required"] if c not in df.columns]
sobran = [c for c in df.columns if c not in contract["required"]]
reglas = [("columnas del contrato presentes", "esquema", "blocking", len(contract["required"]), len(faltan), "ok" if not faltan else "fallo")]
if faltan:
    pf.record_quality(spark, run_id, "bronze", reglas)
    pf.log_event(spark, run_id, "load_panel", "failed", None, f"faltan columnas: {faltan[:15]}")
    raise Exception(f"El panel no cumple el contrato. Faltan: {faltan}. Sobran: {sobran[:15]}. Ajustar `rename_json` o `contract`.")

# COMMAND ----------
n = df.count()
nulos = df.filter(F.col(loan).isNull() | F.col(tcol).isNull()).count()
reglas.append((f"{loan} y {tcol} sin nulos", "completitud", "blocking", n, nulos, "ok" if nulos == 0 else "fallo"))
if tfmt != "none":
    mal = df.filter(F.to_date(F.col(tcol).cast("string"), tfmt).isNull()).count()
    reglas.append((f"{tcol} con formato {tfmt}", "validez", "blocking", n, mal, "ok" if mal == 0 else "fallo"))
dup = n - df.select(loan, tcol).distinct().count()
dup_ok = dup <= n * float(P["max_dup_pct"]) / 100
reglas.append((f"({loan}, {tcol}) único", "unicidad", "blocking", n, dup, "ok" if dup_ok else "fallo"))
cob = df.agg(F.min(tcol), F.max(tcol), F.countDistinct(tcol), F.countDistinct(loan)).first()
reglas.append((f"cobertura {cob[0]}–{cob[1]}: {cob[2]} meses, {cob[3]} préstamos", "cobertura", "warn", 1, 0, "ok"))
pf.record_quality(spark, run_id, "bronze", reglas)
fallos = [r[0] for r in reglas if r[5] == "fallo" and r[2] == "blocking"]
if fallos:
    pf.log_event(spark, run_id, "load_panel", "failed", n, "; ".join(fallos))
    raise Exception("calidad bloqueante: " + "; ".join(fallos))

# COMMAND ----------
out = (df.withColumn("_source_file", F.lit(src)).withColumn("_ingest_ts", F.current_timestamp()).withColumn("_batch_id", F.lit(run_id)))
w = out.write.mode(P["mode"]).option("overwriteSchema", "true") if P["mode"] == "overwrite" else out.write.mode(P["mode"])
if part:
    w = w.partitionBy(part)
w.saveAsTable(target)
filas = spark.table(target).count()
pf.log_event(spark, run_id, "load_panel", "succeeded", filas, f"{target}; {cob[3]} préstamos; {cob[0]}–{cob[1]}")
print(target, filas, "filas;", cob[3], "préstamos;", cob[0], "a", cob[1])
