#!/usr/bin/env python3
"""Validación por mutación de la guarda anti-fuga: cada caso sembrado DEBE ser rechazado.
Un control que nunca se puso en rojo no es un control. Sale con código != 0 si alguno pasa."""
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "agent"))
sys.path.insert(0, str(R / "tools"))
import evaluar_lote as e  # noqa: E402

W = "PARTITION BY id_prestamo ORDER BY indice_mes"
CASOS = {
    "lead": f"lead(cuotas_atrasadas, 3) OVER ({W})",
    "following": f"max(cuotas_atrasadas) OVER ({W} ROWS BETWEEN CURRENT ROW AND 3 FOLLOWING)",
    "malo_peor_mes": "malo_peor_mes_6",
    "particion_sin_marco": "max(cuotas_atrasadas) OVER (PARTITION BY id_prestamo)",
    "count_de_particion": "count(*) OVER (PARTITION BY id_prestamo)",
    "meses_seguimiento": "meses_seguimiento - indice_mes",
    "max_indice_de_particion": "max(indice_mes) OVER (PARTITION BY id_prestamo) - indice_mes",
    "orden_no_temporal": f"max(cuotas_atrasadas) OVER (PARTITION BY id_prestamo ORDER BY saldo ROWS BETWEEN 3 PRECEDING AND CURRENT ROW)",
    "subconsulta": "(SELECT max(cuotas_atrasadas) FROM panel p2 WHERE p2.id_prestamo = id_prestamo)",
}
LEGITIMAS = {  # no deben rechazarse
    "ventana_hacia_atras": f"max(cuotas_atrasadas) OVER ({W} ROWS BETWEEN 5 PRECEDING AND CURRENT ROW)",
    "acumulada": f"max(cuotas_atrasadas) OVER ({W} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)",
    "lag": f"lag(saldo, 3) OVER ({W})",
    "corte_transversal_mismo_mes": "tasa_actual - avg(tasa_actual) OVER (PARTITION BY mes)",
}


def rechaza(sql):
    try:
        e.validar([{"name": "x", "sql": sql, "razon": "t", "familia": "f"}])
        return False
    except SystemExit:
        return True


def vigentes(familias=()):
    import json
    return e.guarda.expresiones_vigentes(json.load(open(R / "config/defaults.json")), R / "features/build_features.py", familias)


vig = vigentes(("refi", "macro", "ltv", "burnout"))  # base + las 4 familias candidatas
mal_vig = [a for a, ex in vig if e.guarda.revisar(ex, e.PROHIBIDAS, "mes", "indice_mes")]


fallos = [k for k, s in CASOS.items() if not rechaza(s)]
falsos = [k for k, s in LEGITIMAS.items() if rechaza(s)]
print(f"variables vigentes aceptadas: {len(vig) - len(mal_vig)}/{len(vig)}")
for k in mal_vig:
    print("  rechaza una vigente:", k)
print(f"fuga detectada: {len(CASOS) - len(fallos)}/{len(CASOS)} | legítimas aceptadas: {len(LEGITIMAS) - len(falsos)}/{len(LEGITIMAS)}")
for k in fallos:
    print("  NO detecta:", k)
for k in falsos:
    print("  rechaza una legítima:", k)
sys.exit(1 if fallos or falsos or mal_vig else 0)
