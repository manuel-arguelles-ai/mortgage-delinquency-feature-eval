#!/usr/bin/env python3
"""Nota: el atraso sintético CRECE con el tiempo; si fuera periódico, el máximo de la partición ya se alcanzaría antes de T y la
prueba no vería la fuga (poder de la prueba). Validación por mutación de la prueba de corte T desplazado: una variable con fuga sembrada DEBE salir en rojo
y las legítimas en verde. Panel sintético (sin datos reales). Corre con el python que tenga duckdb (VENV_PYTHON)."""
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "agent"))
import duckdb  # noqa: E402
import corte_t  # noqa: E402

con = duckdb.connect()
con.execute("""CREATE TABLE panel AS
SELECT 'L' || lpad(CAST(l AS VARCHAR), 3, '0') AS id_prestamo,
       strftime(DATE '2020-01-01' + INTERVAL (m) MONTH, '%Y%m') AS mes, 1000 + l * 24 + m AS indice_mes,
       CAST(floor(m / 5.0) + (l % 3) AS DOUBLE) AS cuotas_atrasadas, 100000.0 - m * 500 + l AS saldo
FROM range(0, 40) t1(l), range(0, 30) t2(m)""")
W = "PARTITION BY id_prestamo ORDER BY indice_mes"
CASOS_FUGA = {
    "futuro_ventana_hasta_el_final": f"max(cuotas_atrasadas) OVER ({W} ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)",
    "particion_completa": "max(cuotas_atrasadas) OVER (PARTITION BY id_prestamo)",
    "lead": f"lead(saldo, 2) OVER ({W})",
    "cuenta_de_filas_del_prestamo": "count(*) OVER (PARTITION BY id_prestamo)",
}
LEGITIMAS = {
    "ventana_hacia_atras": f"max(cuotas_atrasadas) OVER ({W} ROWS BETWEEN 5 PRECEDING AND CURRENT ROW)",
    "acumulada": f"sum(cuotas_atrasadas) OVER ({W} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)",
    "lag": f"lag(saldo, 3) OVER ({W})",
    "cambio": f"saldo / nullif(lag(saldo, 6) OVER ({W}), 0) - 1",
}
Ts = ["202106", "202112"]
vista = lambda T: "SELECT * FROM panel" + (f" WHERE mes <= '{T}'" if T else "")  # noqa: E731
res = corte_t.auditar(con, list(CASOS_FUGA.items()) + list(LEGITIMAS.items()), Ts, vista)
no_detectadas = [n for n in CASOS_FUGA if max(d for _, _, d in res[n]) == 0]
falsas = [n for n in LEGITIMAS if max(d for _, _, d in res[n]) != 0]
print(f"fugas detectadas por el corte T: {len(CASOS_FUGA) - len(no_detectadas)}/{len(CASOS_FUGA)} | legítimas en verde: {len(LEGITIMAS) - len(falsas)}/{len(LEGITIMAS)}")
for n in no_detectadas:
    print("  NO detectada:", n)
for n in falsas:
    print("  falso positivo:", n)
sys.exit(1 if no_detectadas or falsas else 0)
