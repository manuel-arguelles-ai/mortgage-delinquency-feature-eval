#!/usr/bin/env python3
"""Genera los JSON de las rondas de F0, F1 y F3 a partir de la configuración de modelo elegida en validación.

  python3 tools/armar_rondas.py tools/barridos/modelo_final.json
modelo_final.json: {"overrides": {...}}  (los overrides de modelo/muestra del ganador; nada de tablas)
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
B = R / "tools/barridos"
modelo = json.load(open(sys.argv[1]))["overrides"]
VAL = {"train_start": "202001", "train_end": "202106", "test_start": "202207", "test_end": "202212"}


def fus(a, b):
    o = dict(a)
    for k, v in b.items():
        o[k] = fus(o[k], v) if isinstance(v, dict) and isinstance(o.get(k), dict) else v
    return o


def cfg(nombre, desc, extra=None, **k):
    return {"nombre": nombre, "descripcion": desc, "overrides": fus(modelo, extra or {}), **k}


def guardar(nombre, d):
    json.dump(d, open(B / f"{nombre}.json", "w"), ensure_ascii=False, indent=2)
    print("escrito", f"tools/barridos/{nombre}.json", f"({len(d['configuraciones'])} configs × {len(d['semillas'])} semillas)")


PLACEBO = {"features": {"extra": [{"name": "placebo", "sql": "pmod(hash(id_prestamo, mes, 12345), 1000) / 1000.0"}]}, "tables": {"features": "gold.features_placebo"}}
guardar("aa", {"ronda": "aa", "titulo": "A/A: base contra base + variable placebo (ruido sin relación con la etiqueta)", "split": VAL, "semillas": list(range(1, 11)),
               "prepara": [{"only": "build_features", "marca": "gold.features_placebo", "overrides": PLACEBO}],
               "configuraciones": [cfg("base", "Configuración final sin cambios"), cfg("placebo", "Más una variable de ruido", PLACEBO)]})
guardar("sf", {"ronda": "sf", "titulo": "Split fijo: la muestra de préstamos no cambia, varía solo la semilla del modelo", "split": VAL, "semillas": [1, 2, 3, 4, 5],
               "configuraciones": [cfg("muestra_fija", "sample_seed 42 fijo; random_state = semilla", semilla_en="modelo", muestra_fija=42)]})
CENS = {"label": {"mode": "ever", "censoring": "terminal_delinquent_as_bad"}, "tables": {"labels": "gold.labels_cens"}}
guardar("cens", {"ronda": "cens", "titulo": "Censura: préstamos que terminan atrasados antes del horizonte se etiquetan como malos (validación; las etiquetas difieren, no es un delta puro)",
                 "split": VAL, "semillas": [1, 2, 3, 4, 5],
                 "prepara": [{"only": "build_label", "marca": "gold.labels_cens", "overrides": CENS}],
                 "configuraciones": [cfg("base", "Censura por descarte (actual)"), cfg("terminal_malo", "terminal_delinquent_as_bad", {"tables": {"labels": "gold.labels_cens"}})]})
DEV = {"train_start": "202001", "train_end": "202112", "test_start": "202301", "test_end": "202306"}
guardar("mor", {"ronda": "mor", "titulo": "Moratorias 2020-2021: entrenar con 2020 frente a sin 2020 (split de desarrollo B: prueba 2023-01→2023-06)", "split": DEV, "semillas": [1, 2, 3],
                "configuraciones": [cfg("con_2020", "Entrena 2020-01→2021-12"), cfg("sin_2020", "Entrena 2021-01→2021-12", {"split": {"train_start": "202101"}})]})
guardar("pt", {"ronda": "pt", "titulo": "Sensibilidad a la definición: ever contra point (etiquetas distintas: se comparan los Gini, no hay delta puro)", "split": VAL, "semillas": [1, 2, 3],
               "configuraciones": [cfg("ever", "En algún mes de t+1..t+12"), cfg("point", "Exactamente en t+12", {"tables": {"labels": "gold.labels"}})]})
FAMS = ["refi", "macro", "ltv", "burnout"]
prep = [{"only": "build_features", "marca": f"gold.features_fam_{f}",
         "overrides": {"features": {"familias": {f: {"activa": True}}}, "tables": {"features": f"gold.features_fam_{f}"}}} for f in FAMS]
guardar("fam", {"ronda": "fam", "titulo": "Familias con información nueva: una hipótesis cada una, mismas semillas pareadas (validación)", "split": VAL, "semillas": [1, 2, 3, 4, 5],
                "prepara": prep, "configuraciones": [cfg("base", "42 variables base")] + [cfg(f, f"Base + familia {f}", {"tables": {"features": f"gold.features_fam_{f}"}}) for f in FAMS]})
