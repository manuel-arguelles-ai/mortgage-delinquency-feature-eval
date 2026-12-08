#!/usr/bin/env python3
"""Mutación para series externas (se usa la serie TRIMESTRAL de precios: en las mensuales el «más cercano» siempre coincide con el exacto y la prueba no vería la fuga): un as-of con fuga (dato «más cercano» en vez del último disponible) DEBE salir en rojo
en la prueba de corte T; el as-of correcto, en verde. Panel sintético + las series reales de data/externas/."""
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "agent"))
sys.path.insert(0, str(R / "ingestion"))
import duckdb  # noqa: E402
import pandas as pd  # noqa: E402
import corte_t  # noqa: E402
import series_externas as se  # noqa: E402

con = duckdb.connect()
con.execute("""CREATE TABLE panel AS SELECT 'L' || CAST(l AS VARCHAR) AS id_prestamo, strftime(DATE '2020-01-01' + INTERVAL (m) MONTH, '%Y%m') AS mes, 'CA' AS estado_eeuu
               FROM range(0, 5) t1(l), range(0, 36) t2(m)""")
con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
original = pd.merge_asof


def correr(direccion):
    pd.merge_asof = lambda *a, **k: original(*a, **{**k, "direction": direccion})
    try:
        def vista(T):
            for n, df in se.construir(None if T is None else int(T)).items():
                con.register("df_tmp", df)
                con.execute(f"CREATE OR REPLACE TABLE bronze.{n} AS SELECT CAST(mes AS VARCHAR) AS mes, * EXCLUDE (mes, mes_dato) FROM df_tmp")
            return ("SELECT p.*, pr.indice_precios AS ext_precios FROM (SELECT * FROM panel" + (f" WHERE mes <= '{T}'" if T else "") +
                    ") p LEFT JOIN bronze.ext_precios_estado pr ON pr.estado = p.estado_eeuu AND pr.mes = p.mes")
        r = corte_t.auditar(con, [("ext_precios", "ext_precios")], ["202108", "202111"], vista)
        return max(d for _, _, d in r["ext_precios"])
    finally:
        pd.merge_asof = original


bueno, malo = correr("backward"), correr("nearest")
print(f"as-of correcto: dif máx {bueno} (debe ser 0) | as-of con fuga: dif máx {malo} (debe ser > 0)")
sys.exit(0 if bueno == 0 and malo > 0 else 1)
