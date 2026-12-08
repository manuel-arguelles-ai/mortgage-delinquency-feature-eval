# Databricks notebook source
# MAGIC %md
# MAGIC # train
# MAGIC Entrena y evalúa con split temporal. Todo sale de `config/defaults.json` → `split`, `model`, `baseline` (+ `overrides`).
# MAGIC Reporta **AUC, Gini y PR-AUC** (el Gini para compararse con la línea base del solicitante; el PR-AUC porque con <1 % de positivos el AUC se ve optimista).
# MAGIC Guarda cada corrida en `gold.model_metrics` y la importancia de variables en `gold.feature_importance`.

# COMMAND ----------
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))
import mlflow
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

import pf_common as pf

dbutils.widgets.text("run_id", "manual")
run_id = dbutils.widgets.get("run_id")
cfg = pf.load_config(dbutils)
C, T, K, S, M = pf.CATALOG, cfg["tables"], cfg["columns"], cfg["split"], cfg["model"]
loan, mes, dq = K["loan"], K["month"], K["dq"]
pf.log_event(spark, run_id, "train", "started", None, json.dumps({"split": S, "model": M["type"]}))

def cargar(desde, hasta, frac, filtro=""):
    cond = f"f.{mes} BETWEEN '{desde}' AND '{hasta}'" + (f" AND ({filtro})" if filtro else "")
    muestra = f"AND pmod(hash(f.{loan}, {int(S['sample_seed'])}), 1000) < {int(frac * 1000)}" if frac < 1 else ""
    return spark.sql(f"SELECT f.*, l.label FROM {C}.{T['features']} f JOIN {C}.{T['labels']} l USING ({loan}, {mes}) WHERE {cond} {muestra}").toPandas()

tr = cargar(S["train_start"], S["train_end"], S["sample_train"], S.get("train_filter", ""))
te = cargar(S["test_start"], S["test_end"], S["sample_test"])
meta = {loan, mes, K["month_idx"], "label"}
X_cols = [c for c in tr.columns if c not in meta]
cat = [c for c in X_cols if tr[c].dtype == object or str(tr[c].dtype) in ("string", "category")]
for c in cat:  # codificación ordinal con las categorías vistas en entrenamiento; las nuevas quedan como NaN
    cats = pd.Categorical(tr[c]).categories
    for d in (tr, te):
        cod = pd.Categorical(d[c], categories=cats).codes.astype("float32")
        d[c] = np.where(cod < 0, np.nan, cod)
Xtr, ytr = tr[X_cols].astype("float32"), tr["label"].astype(int)
Xte, yte = te[X_cols].astype("float32"), te["label"].astype(int)
print(f"train {len(tr):,} filas ({ytr.mean()*100:.3f} % positivos) | test {len(te):,} filas ({yte.mean()*100:.3f} % positivos) | {len(X_cols)} variables")
assert ytr.sum() > 0 and yte.sum() > 0, "no hay positivos en train o test: revisar split y etiqueta"

# COMMAND ----------
params = dict(M["params"])
spw = (len(ytr) - ytr.sum()) / ytr.sum() if M["scale_pos_weight"] == "auto" else float(M["scale_pos_weight"])
semilla_modelo = int(M["random_state"]) if M.get("random_state") is not None else int(S["sample_seed"])  # separable de la muestra de préstamos
ES = M.get("early_stopping", {})
mejor_iter = None
if M["type"] == "xgboost":
    if ES.get("enabled"):  # los últimos N meses del ENTRENAMIENTO validan el número de árboles; la prueba no se toca
        cortes = sorted(tr[mes].unique())
        eval_m = set(cortes[-int(ES["months"]):])
        ev = tr[mes].isin(eval_m).values
        modelo = XGBClassifier(**params, scale_pos_weight=spw, eval_metric="aucpr", random_state=semilla_modelo, early_stopping_rounds=int(ES["rounds"]))
        modelo.fit(Xtr[~ev], ytr[~ev], eval_set=[(Xtr[ev], ytr[ev])], verbose=False)
        mejor_iter = int(modelo.best_iteration) + 1
        print(f"parada temprana: {mejor_iter} árboles de {params.get('n_estimators')}")
    else:
        modelo = XGBClassifier(**params, scale_pos_weight=spw, eval_metric="aucpr", random_state=semilla_modelo)
        modelo.fit(Xtr, ytr)
else:
    raise ValueError(f"tipo de modelo no soportado: {M['type']}")
p = modelo.predict_proba(Xte)[:, 1]
auc = roc_auc_score(yte, p)
res = {"auc": auc, "gini": 2 * auc - 1, "pr_auc": average_precision_score(yte, p), "pr_auc_azar": float(yte.mean())}
top = np.argsort(-p)[: max(1, int(0.05 * len(p)))]
res["captura_top5pct"] = float(yte.values[top].sum() / yte.sum())
naive = roc_auc_score(yte, Xte[dq].fillna(0))
res["gini_solo_cuotas_atrasadas"] = 2 * naive - 1
sub = {}
for nombre, expr in cfg["evaluation"]["subsets"].items():
    m = Xte.eval(expr).values
    if m.sum() and yte.values[m].sum() and (yte.values[m] == 0).any():
        a = roc_auc_score(yte.values[m], p[m])
        sub[nombre] = {"n": int(m.sum()), "pos_pct": float(100 * yte.values[m].mean()), "auc": float(a), "gini": float(2 * a - 1),
                       "pr_auc": float(average_precision_score(yte.values[m], p[m]))}
BS = cfg["evaluation"].get("bootstrap", {})
if BS.get("n", 0) > 0:  # IC95 por bootstrap de PRÉSTAMOS (las filas de un mismo préstamo no son independientes)
    def ic_gini(y, pr, ids, n, seed):
        rng = np.random.default_rng(seed)
        cod, _ = pd.factorize(ids)
        orden = np.argsort(cod, kind="stable")
        grupos = np.split(orden, np.flatnonzero(np.diff(cod[orden])) + 1)
        k, vals = len(grupos), []
        for _ in range(int(n)):
            idx = np.concatenate([grupos[i] for i in rng.integers(0, k, k)])
            if y[idx].min() != y[idx].max():
                vals.append(2 * roc_auc_score(y[idx], pr[idx]) - 1)
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    ids = te[loan].values
    res["gini_ic95"] = ic_gini(yte.values, p, ids, BS["n"], BS.get("seed", 7))
    for nombre in BS.get("subsets", []):
        if nombre in sub:
            m = Xte.eval(cfg["evaluation"]["subsets"][nombre]).values
            sub[nombre]["gini_ic95"] = ic_gini(yte.values[m], p[m], ids[m], BS["n"], BS.get("seed", 7))
    print("IC95 bootstrap por préstamo:", res["gini_ic95"], {k: v.get("gini_ic95") for k, v in sub.items()})
if mejor_iter:
    res["arboles_usados"] = mejor_iter
res["subconjuntos"] = sub
base = cfg["baseline"]["gini"]
res["gini_baseline"] = base
res["diferencia_vs_baseline"] = res["gini"] - base
print(json.dumps({k: (round(float(v), 4) if isinstance(v, (int, float)) else v) for k, v in res.items()}, indent=1))

# COMMAND ----------
mlflow.set_registry_uri("databricks-uc")
try:
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run(run_name=f"train_{run_id}") as r:
        mlflow.log_params({"horizonte": cfg["label"]["horizon"], "umbral": cfg["label"]["threshold"], "modo": cfg["label"]["mode"],
                           "censura": cfg["label"]["censoring"], "n_variables": len(X_cols), "n_train": len(tr), "n_test": len(te)})
        mlflow.log_metrics({k: float(v) for k, v in res.items() if isinstance(v, (int, float))})
        for n_, m_ in sub.items():
            mlflow.log_metrics({f"{n_}_{k_}": float(v_) for k_, v_ in m_.items()})
        mlflow_run = r.info.run_id
except Exception as e:  # el experimento no debe bloquear la corrida
    mlflow_run = f"sin_mlflow: {str(e)[:120]}"

sub["_global"] = {k: res[k] for k in ("gini", "gini_ic95", "arboles_usados") if k in res}  # el IC95 global viaja en el JSON de subconjuntos
fila = [(run_id, mlflow_run, json.dumps({k: cfg[k] for k in ("label", "split", "model")}), len(X_cols), len(tr), len(te), float(ytr.mean()), float(yte.mean()),
         res["auc"], res["gini"], res["pr_auc"], res["captura_top5pct"], res["gini_solo_cuotas_atrasadas"], float(base), json.dumps(sub))]
cols_m = "run_id string, mlflow_run string, config string, n_vars int, n_train bigint, n_test bigint, pos_train double, pos_test double, auc double, gini double, pr_auc double, captura_top5pct double, gini_solo_dq double, gini_baseline double, subconjuntos string"
spark.createDataFrame(fila, cols_m).withColumn("logged_at", F.current_timestamp()).write.mode("append").option("mergeSchema", "true").saveAsTable(f"{C}.{T['metrics']}")
imp = pd.DataFrame({"run_id": run_id, "variable": X_cols, "importancia": modelo.feature_importances_.astype(float)}).sort_values("importancia", ascending=False)
spark.createDataFrame(imp).write.mode("append").saveAsTable(f"{C}.{T['importance']}")
pf.log_event(spark, run_id, "train", "succeeded", len(te), f"gini={res['gini']:.4f} auc={res['auc']:.4f} pr_auc={res['pr_auc']:.4f} (baseline {base})")
print(imp.head(15).to_string(index=False))
