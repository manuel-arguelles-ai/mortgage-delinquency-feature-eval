"""Utilidades compartidas por los notebooks del job: auditoría de corridas y resultados de calidad."""
import datetime as dt
import json
import os

from pyspark.sql import types as T

CATALOG = "pffeat"


def _now():
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


def ensure_ops(spark):
    spark.sql(f"""CREATE TABLE IF NOT EXISTS {CATALOG}.ops.pipeline_runs (
        run_id STRING, task STRING, status STRING, rows BIGINT, detail STRING, logged_at TIMESTAMP)""")
    spark.sql(f"""CREATE TABLE IF NOT EXISTS {CATALOG}.ops.quality_results (
        run_id STRING, layer STRING, rule STRING, dimension STRING, severity STRING,
        checked BIGINT, failed BIGINT, pct_failed DOUBLE, status STRING, logged_at TIMESTAMP)""")


def log_event(spark, run_id, task, status, rows=None, detail=""):
    """Una fila por tarea y estado (started/succeeded/failed): responde '¿qué corrió y cuándo?'."""
    ensure_ops(spark)
    schema = T.StructType([
        T.StructField("run_id", T.StringType()), T.StructField("task", T.StringType()), T.StructField("status", T.StringType()),
        T.StructField("rows", T.LongType()), T.StructField("detail", T.StringType()), T.StructField("logged_at", T.TimestampType())])
    spark.createDataFrame([(run_id, task, status, rows, detail[:2000], _now())], schema).write.mode("append").saveAsTable(f"{CATALOG}.ops.pipeline_runs")


def record_quality(spark, run_id, layer, rules):
    """rules: lista de (regla, dimensión, severidad, revisados, fallidos, estado). Devuelve las filas escritas."""
    ensure_ops(spark)
    schema = T.StructType([
        T.StructField("run_id", T.StringType()), T.StructField("layer", T.StringType()), T.StructField("rule", T.StringType()),
        T.StructField("dimension", T.StringType()), T.StructField("severity", T.StringType()), T.StructField("checked", T.LongType()),
        T.StructField("failed", T.LongType()), T.StructField("pct_failed", T.DoubleType()), T.StructField("status", T.StringType()),
        T.StructField("logged_at", T.TimestampType())])
    rows = [(run_id, layer, r, dim, sev, int(chk), int(fail), (fail / chk if chk else 0.0), status, _now()) for r, dim, sev, chk, fail, status in rules]
    spark.createDataFrame(rows, schema).write.mode("append").saveAsTable(f"{CATALOG}.ops.quality_results")
    return rows


def deep_merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config(dbutils, defaults="defaults.json"):
    """config/<defaults> fusionado con el widget `overrides` (JSON parcial). Es el único lugar donde viven los parámetros del pipeline."""
    with open(os.path.join(os.getcwd(), "..", "config", defaults)) as f:
        base = json.load(f)
    dbutils.widgets.text("overrides", "{}")
    crudo = dbutils.widgets.get("overrides") or "{}"
    try:
        extra = json.loads(crudo)
    except json.JSONDecodeError:
        extra = json.loads(crudo.replace('""', '"'))  # la CLI a veces deja las comillas dobladas (CSV de --params)
    return deep_merge(base, extra)
