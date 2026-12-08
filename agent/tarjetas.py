#!/usr/bin/env python3
"""Genera tarjetas de conocimiento desde los resultados (una por prueba) y las agrega a agent/tarjetas.jsonl sin duplicar.

  .venv/bin/python agent/tarjetas.py lotes       # una tarjeta por candidata de cada lote de agent/bitacora.jsonl
  .venv/bin/python agent/tarjetas.py familias    # una tarjeta por familia desde pffeat.gold.familias_resultado
"""
import json
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "tools"))
SALIDA = R / "agent/tarjetas.jsonl"
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=R, capture_output=True, text=True).stdout.strip()
ahora = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def existentes():
    return {json.loads(l)["id"] for l in open(SALIDA) if l.strip()} if SALIDA.exists() else set()


def escribir(nuevas):
    ya = existentes()
    nuevas = [t for t in nuevas if t["id"] not in ya]
    with open(SALIDA, "a") as f:
        for t in nuevas:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"{len(nuevas)} tarjetas nuevas ({len(ya)} ya existían)")


def de_lotes():
    out = []
    for l in (json.loads(x) for x in open(R / "agent/bitacora.jsonl") if x.strip()):
        for c in l["candidatas"]:
            imp = l["importancia_candidatas"].get(c["name"])
            out.append({"id": f"feat-{c['name']}", "schema_version": 1, "estado": "inconclusa", "creada_utc": ahora,
                        "proponente": {"tipo": "agente", "detalle": "propuesta manual asistida; lote " + l["lote"]},
                        "hipotesis": {"enunciado": c["razon"], "familia": c["familia"], "fuente_idea": {"tipo": "propia", "uso": "propia"}},
                        "implementacion": {"sql": c["sql"], "tablas_fuente": ["pffeat.bronze.panel_raw"], "convencion_fecha": "solo meses <= t (ventana hacia atrás)"},
                        "guarda_fuga": {"estatica": "ok", "corte_desplazado": "no_corrido"},
                        "medicion": {"baseline_id": "base-original-2026-10-23", "contexto": l.get("contexto", "test"), "semillas": len(l["semillas"]),
                                     "delta_gini": l["delta_medio"], "error_estandar": l["error_estandar"], "mde_gini": None, "p_valor": None, "p_ajustado": None,
                                     "regla": "2 errores estándar, semillas pareadas", "medido_en_lote": True},
                        "veredicto": {"resultado": "inconclusa", "codigos_razon": ["medido_en_lote", "bajo_mde"],
                                      "explicacion": f"Medida junto a otras {len(l['candidatas']) - 1}: el lote entero dio {l['delta_medio']:+.4f} (ee {l['error_estandar']}). Importancia individual en el modelo: {imp}."},
                        "reproducibilidad": {"git_commit": commit, "tablas": [f"pffeat.gold.model_metrics_{l['lote']}_s*"]}})
    return out


NOTAS_TEST = {"ltv": " En el TEST 2024 la familia no se confirmó: +0,0001 sobre el modelo sin ella (docs/resultado_final.md); por parsimonia convendría dejarla fuera."}


def de_familias(tabla="gold.familias_resultado"):
    from dbsql import run
    filas = run(f"SELECT familia, hipotesis, vars, delta_gini, ee, mde, p_valor, p_ajustado, aceptada, semillas, expresiones FROM pffeat.{tabla}", show=False)
    out = []
    for fam, hip, vars_, d, ee, mde, p, pa, ac, n, expr in filas:
        ac = str(ac).lower() == "true"
        d, ee, mde, p, pa = (None if x is None else float(x) for x in (d, ee, mde, p, pa))
        razones = [] if ac else (["no_supera_holm"] if (pa is not None and pa >= 0.05) else ["bajo_mde"])
        out.append({"id": f"fam-{fam}", "schema_version": 1, "estado": "aceptada" if ac else ("rechazada" if d is not None and d < 0 else "inconclusa"),
                    "creada_utc": ahora, "proponente": {"tipo": "humano", "detalle": "familia definida en la spec (informe de investigación §3.4)"},
                    "hipotesis": {"enunciado": hip, "familia": fam, "fuente_idea": {"tipo": "literatura", "url": "https://arxiv.org/abs/1607.02470", "uso": "idea_reformulada"}},
                    "implementacion": {"sql": expr, "tablas_fuente": ["pffeat.bronze.ext_*"], "convencion_fecha": "series as-of: solo datos publicados antes del mes t"},
                    "guarda_fuga": {"estatica": "ok", "corte_desplazado": "ok"},
                    "medicion": {"baseline_id": "base-config-final-validacion", "contexto": "validacion", "semillas": int(n), "delta_gini": d, "error_estandar": ee,
                                 "mde_gini": mde, "p_valor": p, "p_ajustado": pa, "regla": "Holm entre las 4 familias; aceptar si p_ajustado<0,05 y delta>=MDE"},
                    "veredicto": {"resultado": "aceptada" if ac else ("rechazada" if d is not None and d < 0 else "inconclusa"), "codigos_razon": razones,
                                  "explicacion": f"delta {d}, p ajustado {pa}, MDE {mde}." + NOTAS_TEST.get(fam, "")},
                    "reproducibilidad": {"git_commit": commit, "tablas": ["pffeat.gold.familias_resultado", f"pffeat.gold.model_metrics_fam_{fam}_s*"]}})
    return out


if __name__ == "__main__":
    if sys.argv[1] == "familias":  # regenera las tarjetas de familia (las notas del test pueden cambiar)
        if SALIDA.exists():
            previas = [l for l in open(SALIDA) if l.strip() and not json.loads(l)["id"].startswith("fam-")]
            SALIDA.write_text("".join(previas))
        escribir(de_familias() + de_familias("gold.familias_refinadas"))
    else:
        escribir(de_lotes())
