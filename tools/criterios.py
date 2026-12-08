#!/usr/bin/env python3
"""Seguimiento de los criterios de aceptación de docs/spec.md.

  python3 tools/criterios.py verificar          # corre las verificaciones automáticas y guarda el estado
  python3 tools/criterios.py estado             # resumen: tres números, no uno
  python3 tools/criterios.py firmar F1-06 --por Manu --nota "5 préstamos coinciden"   # criterios manuales o de decisión
  python3 tools/criterios.py md                 # regenera las tablas de docs/spec.md desde docs/criterios.json

Estados: cumple | falla | pendiente (aún no se puede verificar: falta un archivo o una tabla) | error (la verificación misma falló).
Se reportan por separado lo verificable por máquina y lo que exige a una persona; jamás una sola fracción.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
CRIT = R / "docs/criterios.json"
ESTADO = R / "docs/criterios_estado.json"
SPEC = R / "docs/spec.md"
MAQUINA = ("auto", "corrida")


def cargar():
    return json.load(open(CRIT))["criterios"]


def estados():
    return json.load(open(ESTADO)) if ESTADO.exists() else {}


def guardar(e):
    json.dump(e, open(ESTADO, "w"), ensure_ascii=False, indent=1, sort_keys=True)


def verificar_uno(c):
    for ruta in c.get("requiere", []):
        if not (R / ruta).exists():
            return "pendiente", f"falta {ruta}"
    v = c["verifica"]
    if "cmd" in v:
        r = subprocess.run(v["cmd"], shell=True, cwd=R, capture_output=True, text=True)
        ult = (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
        return ("cumple" if r.returncode == 0 else "falla"), ult[0][:200]
    sys.path.insert(0, str(R / "tools"))
    from dbsql import run
    try:
        filas = run(v["sql"], show=False)
        ok = str(filas[0][0]).lower() == "true"
        return ("cumple" if ok else "falla"), f"consulta -> {filas[0][0]}"
    except Exception as e:  # tabla aún inexistente = pendiente; otro fallo = error del instrumento
        m = str(e)
        if "TABLE_OR_VIEW_NOT_FOUND" in m or "cannot be found" in m or "does not exist" in m:
            return "pendiente", "aún no existe la tabla"
        return "error", m.splitlines()[0][:200]


def cmd_verificar(_):
    est = estados()
    for c in cargar():
        if c["tipo"] in MAQUINA:
            s, ev = verificar_uno(c)
            est[c["id"]] = {"estado": s, "evidencia": ev, "fecha": time.strftime("%Y-%m-%d %H:%M")}
            print(f"{c['id']:<7}{s:<10}{ev}")
    guardar(est)
    cmd_estado(None)


def cmd_firmar(a):
    ids = {c["id"]: c for c in cargar()}
    c = ids.get(a.id)
    assert c and c["tipo"] in ("manual", "decision"), "solo se firman criterios manuales o de decisión"
    est = estados()
    est[a.id] = {"estado": "cumple", "evidencia": f"firmado por {a.por}: {a.nota}", "fecha": time.strftime("%Y-%m-%d %H:%M")}
    guardar(est)
    print(a.id, "firmado")


def cmd_estado(_):
    est, crit = estados(), cargar()
    def e(c):
        return est.get(c["id"], {}).get("estado", "pendiente")
    maq = [c for c in crit if c["tipo"] in MAQUINA]
    per = [c for c in crit if c["tipo"] not in MAQUINA]
    print(f"\nTotal de criterios: {len(crit)}")
    print(f"  Verificables por máquina: {sum(e(c) == 'cumple' for c in maq)}/{len(maq)} cumplen  "
          f"({sum(e(c) == 'falla' for c in maq)} fallan, {sum(e(c) == 'pendiente' for c in maq)} pendientes, {sum(e(c) == 'error' for c in maq)} con error)")
    print(f"  Requieren a una persona:  {sum(e(c) == 'cumple' for c in per)}/{len(per)} firmados")
    print("\nPor fase (máquina | persona):")
    for f in dict.fromkeys(c["fase"] for c in crit):
        m = [c for c in maq if c["fase"] == f]
        p = [c for c in per if c["fase"] == f]
        print(f"  {f:<3} {sum(e(c) == 'cumple' for c in m)}/{len(m)} | {sum(e(c) == 'cumple' for c in p)}/{len(p)}")


ICONO = {"cumple": "✅ cumple", "falla": "❌ falla", "pendiente": "⏳ pendiente", "error": "⚠️ error"}


def cmd_md(_):
    est, crit = estados(), cargar()
    texto = SPEC.read_text()
    for f in dict.fromkeys(c["fase"] for c in crit):
        filas = ["| ID | Tipo | Criterio | Estado |", "|---|---|---|---|"]
        for c in [c for c in crit if c["fase"] == f]:
            s = est.get(c["id"], {}).get("estado", "pendiente")
            filas.append(f"| {c['id']} | {c['tipo']} | {c['enunciado']}{' ' + '_(' + c['nota'] + ')_' if c.get('nota') else ''} | {ICONO[s]} |")
        bloque = f"<!-- criterios:{f} (generado por tools/criterios.py md; no editar a mano) -->\n" + "\n".join(filas) + f"\n<!-- /criterios:{f} -->"
        texto, n = re.subn(rf"<!-- criterios:{f}\b.*?<!-- /criterios:{f} -->", lambda _m: bloque, texto, flags=re.S)
        assert n == 1, f"falta el marcador de la fase {f} en spec.md"
    SPEC.write_text(texto)
    print("spec.md actualizado")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="c", required=True)
    sub.add_parser("verificar").set_defaults(f=cmd_verificar)
    sub.add_parser("estado").set_defaults(f=cmd_estado)
    sub.add_parser("md").set_defaults(f=cmd_md)
    p = sub.add_parser("firmar")
    p.add_argument("id")
    p.add_argument("--por", required=True)
    p.add_argument("--nota", required=True)
    p.set_defaults(f=cmd_firmar)
    a = ap.parse_args()
    a.f(a)
