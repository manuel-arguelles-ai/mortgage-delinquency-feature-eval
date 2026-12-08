#!/usr/bin/env python3
"""Valida agent/tarjetas.jsonl contra agent/tarjeta.schema.json y comprueba cobertura.

  .venv/bin/python agent/validar_bitacora.py                    # esquema
  .venv/bin/python agent/validar_bitacora.py --cobertura        # cada candidata evaluada (bitacora.jsonl) tiene su tarjeta
  .venv/bin/python agent/validar_bitacora.py --min-familias 4    # al menos N tarjetas de familias (id fam-*)
"""
import argparse
import json
import sys
from pathlib import Path

import jsonschema

R = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--cobertura", action="store_true")
ap.add_argument("--min-familias", type=int, default=0)
a = ap.parse_args()
schema = json.load(open(R / "agent/tarjeta.schema.json"))
ruta = R / "agent/tarjetas.jsonl"
tarjetas = [json.loads(l) for l in open(ruta) if l.strip()] if ruta.exists() else []
errores = []
ids = set()
for i, t in enumerate(tarjetas, 1):
    for e in jsonschema.Draft202012Validator(schema).iter_errors(t):
        errores.append(f"tarjeta {i} ({t.get('id')}): {e.message[:120]}")
    if t.get("id") in ids:
        errores.append(f"id repetido: {t['id']}")
    ids.add(t.get("id"))
if a.cobertura:
    evaluadas = {f"feat-{c['name']}" for l in open(R / "agent/bitacora.jsonl") if l.strip() for c in json.loads(l)["candidatas"]}
    faltan = sorted(evaluadas - ids)
    print(f"cobertura: {len(evaluadas) - len(faltan)}/{len(evaluadas)} candidatas evaluadas con tarjeta")
    errores += [f"sin tarjeta: {x}" for x in faltan]
if a.min_familias:
    n = sum(1 for i in ids if str(i).startswith("fam-"))
    print(f"tarjetas de familia: {n} (mínimo {a.min_familias})")
    if n < a.min_familias:
        errores.append("faltan tarjetas de familia")
print(f"{len(tarjetas)} tarjetas, {len(errores)} errores")
for e in errores[:20]:
    print("  ", e)
sys.exit(1 if errores else 0)
