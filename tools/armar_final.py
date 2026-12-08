#!/usr/bin/env python3
"""Arma la ronda de confirmación en el TEST real a partir de lo aceptado en validación (consume presupuesto de consultas al test).

  .venv/bin/python tools/armar_final.py tools/barridos/modelo_final.json
Lee las familias aceptadas de pffeat.gold.familias_resultado. Genera tools/barridos/fin.json con dos configuraciones sobre el test:
  final         configuración del modelo + familias aceptadas
  sin_familias  configuración del modelo con las 42 variables base (atribuye el aporte de las familias)
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "tools"))
from dbsql import run  # noqa: E402

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("modelo")
ap.add_argument("--entrena-desde", default="", help="mes inicial del entrenamiento (p. ej. 202101 si la auditoría de moratorias lo respalda)")
a = ap.parse_args()
modelo = json.load(open(a.modelo))["overrides"]
aceptadas = [r[0] for r in run("SELECT familia FROM pffeat.gold.familias_resultado WHERE aceptada", show=False)]
BS = {"evaluation": {"bootstrap": {"n": 100, "seed": 7, "subsets": ["al_dia"]}}}


def fus(a, b):
    o = dict(a)
    for k, v in b.items():
        o[k] = fus(o[k], v) if isinstance(v, dict) and isinstance(o.get(k), dict) else v
    return o


cfgs = [{"nombre": "sin_familias", "descripcion": "Modelo final, 42 variables base, entrena 2020-01→2022-12", "overrides": fus(modelo, BS)}]
prep = []
base_desde = fus(modelo, {"split": {"train_start": a.entrena_desde}}) if a.entrena_desde else modelo
if a.entrena_desde:
    cfgs.append({"nombre": "sin_2020", "descripcion": f"Modelo final, 42 variables base, entrena desde {a.entrena_desde}", "overrides": fus(base_desde, BS)})
if aceptadas:
    ov = {"features": {"familias": {f: {"activa": True} for f in aceptadas}}, "tables": {"features": "gold.features_final"}}
    prep = [{"only": "build_features", "marca": "gold.features_final", "overrides": ov}]
    cfgs.append({"nombre": "final", "descripcion": f"Modelo final + familias aceptadas ({', '.join(aceptadas)})" + (f", entrena desde {a.entrena_desde}" if a.entrena_desde else ""),
                 "overrides": fus(fus(base_desde, BS), {"tables": {"features": "gold.features_final"}})})
d = {"ronda": "fin", "titulo": "Confirmación en el TEST 2024 (consume consultas al test; cada una se registra en docs/holdout_log.jsonl)", "semillas": [1, 2, 3, 4, 5],
     "prepara": prep, "configuraciones": cfgs}
json.dump(d, open(R / "tools/barridos/fin.json", "w"), ensure_ascii=False, indent=2)
print("familias aceptadas:", aceptadas or "ninguna", "->", [c["nombre"] for c in cfgs])
