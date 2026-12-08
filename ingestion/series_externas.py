#!/usr/bin/env python3
"""Series públicas para las familias de variables (F3): construye tablas MENSUALES «as-of» y las carga a Databricks.

Regla de disponibilidad (el valor del mes t solo usa lo que ya se habría publicado antes de t):
  tasa de mercado (Freddie Mac PMMS)  dato del mes m disponible desde m+1
  desempleo estatal (BLS vía FRED)    dato del mes m disponible desde m+2
  precios de vivienda (FHFA, trimestral por estado)  trimestre que cierra en m disponible desde m+3
Cada tabla de salida tiene una fila por (clave, mes t) con el último dato disponible en t. Se usa la última versión de cada serie
(no la de tiempo real): las revisiones posteriores no se pueden reconstruir; es un límite declarado en docs/series_externas.md.

  python3 ingestion/series_externas.py --descargar     # baja las fuentes (guarda lo filtrado en data/externas/)
  python3 ingestion/series_externas.py --construir     # genera data/externas/ext_*.csv y valida el contrato
  python3 ingestion/series_externas.py --cargar        # sube a pffeat.bronze (volumen landing + read_files)
"""
import argparse
import io
import subprocess
import sys
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent.parent
D = R / "data/externas"
DESDE, HASTA = 201801, 202512
UA = "Mozilla/5.0 (research; mortgage-delinquency-feature-eval)"
ESTADOS = ["AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA", "HI", "IA", "ID", "IL", "IN", "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN",
           "MO", "MS", "MT", "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV", "WY"]


def curl(url, destino):
    r = subprocess.run(["curl", "-s", "-L", "-m", "120", "-A", UA, "-o", str(destino), "-w", "%{http_code}", url], capture_output=True, text=True)
    assert r.stdout == "200", f"{url} -> {r.stdout}"


def ordinal(m):  # yyyymm -> meses absolutos
    return m // 100 * 12 + m % 100 - 1


def desde_ordinal(o):
    return (o // 12) * 100 + o % 12 + 1


def descargar():
    D.mkdir(parents=True, exist_ok=True)
    curl("https://www.freddiemac.com/pmms/docs/PMMS_history.csv", D / "raw_pmms.csv")
    for e in ESTADOS:
        curl(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={e}UR", D / f"raw_ur_{e}.csv")
    tmp = D / "hpi_master.tmp"
    curl("https://www.fhfa.gov/hpi/download/monthly/hpi_master.csv", tmp)
    h = pd.read_csv(tmp, low_memory=False)
    h = h[(h.hpi_type == "traditional") & (h.hpi_flavor == "all-transactions") & (h.frequency == "quarterly") & (h.level == "State")]
    h[["place_id", "yr", "period", "index_nsa"]].to_csv(D / "raw_hpi_estado.csv", index=False)
    tmp.unlink()
    print("descargado en", D)


def asof(raw, claves, t0, t1):
    """raw: columnas claves + mes_dato, disponible (yyyymm), y valores. Devuelve la tabla mensual con el último dato disponible en cada t."""
    meses = [desde_ordinal(o) for o in range(ordinal(t0), ordinal(t1) + 1)]
    out = []
    for k, g in (raw.groupby(claves) if claves else [(None, raw)]):
        g = g.assign(_o=g.disponible.map(ordinal)).sort_values("_o")
        base = pd.DataFrame({"mes": meses, "_o": [ordinal(m) for m in meses]})
        m = pd.merge_asof(base, g, on="_o", direction="backward")
        if claves:
            for c, v in zip(claves, k if isinstance(k, tuple) else (k,)):
                m[c] = v
        out.append(m.drop(columns=["_o", "disponible"]))
    return pd.concat(out, ignore_index=True)


def construir(T=None, carpeta=D):
    """T: solo se usan datos con disponible <= T (prueba de corte T desplazado)."""
    p = pd.read_csv(carpeta / "raw_pmms.csv")
    p["fecha"] = pd.to_datetime(p["date"], format="%m/%d/%Y")
    p["m"] = p.fecha.dt.year * 100 + p.fecha.dt.month
    pm = p.groupby("m").pmms30.mean().reset_index().rename(columns={"m": "mes_dato", "pmms30": "tasa_mercado"})
    pm["tasa_mercado_prom12m"] = pm.tasa_mercado.rolling(12, min_periods=12).mean()
    pm["disponible"] = [desde_ordinal(ordinal(m) + 1) for m in pm.mes_dato]
    ext_tasa = asof(pm[pm.mes_dato >= 200001][["mes_dato", "disponible", "tasa_mercado", "tasa_mercado_prom12m"]], [], DESDE, HASTA)

    frames = []
    for e in ESTADOS:
        u = pd.read_csv(carpeta / f"raw_ur_{e}.csv")
        u.columns = ["f", "desempleo"]
        u["desempleo"] = pd.to_numeric(u.desempleo, errors="coerce")  # oct-2025: la encuesta no se recolectó; queda ausente
        fecha = pd.to_datetime(u.f)
        u["mes_dato"] = fecha.dt.year * 100 + fecha.dt.month
        u = u.set_index("mes_dato").reindex([desde_ordinal(o) for o in range(ordinal(197601), ordinal(u.mes_dato.max()) + 1)])
        u["desempleo_cambio_6m"] = u.desempleo - u.desempleo.shift(6)  # sobre índice mensual completo: shift = meses reales
        u["desempleo_cambio_12m"] = u.desempleo - u.desempleo.shift(12)
        u = u.dropna(subset=["desempleo"]).reset_index().rename(columns={"index": "mes_dato"})
        u["estado"] = e
        u["disponible"] = [desde_ordinal(ordinal(m) + 2) for m in u.mes_dato]
        frames.append(u[["estado", "mes_dato", "disponible", "desempleo", "desempleo_cambio_6m", "desempleo_cambio_12m"]])
    ext_desemp = asof(pd.concat(frames), ["estado"], DESDE, HASTA)

    h = pd.read_csv(carpeta / "raw_hpi_estado.csv")
    h = h[h.place_id.isin(ESTADOS)].copy()
    h["mes_dato"] = h.yr * 100 + h.period * 3  # el trimestre cierra en 3, 6, 9, 12
    h = h.sort_values(["place_id", "mes_dato"])
    h["precios_cambio_12m"] = h.groupby("place_id").index_nsa.pct_change(4)
    h["disponible"] = [desde_ordinal(ordinal(m) + 3) for m in h.mes_dato]
    h = h.rename(columns={"place_id": "estado", "index_nsa": "indice_precios"})
    ext_prec = asof(h[["estado", "mes_dato", "disponible", "indice_precios", "precios_cambio_12m"]], ["estado"], DESDE, HASTA)

    if T is not None:  # reconstruir usando solo lo disponible hasta T: los valores con mes <= T no deben cambiar
        t = ordinal(T)
        pm_t = pm[pm.disponible.map(ordinal) <= t]
        ext_tasa = asof(pm_t[pm_t.mes_dato >= 200001][["mes_dato", "disponible", "tasa_mercado", "tasa_mercado_prom12m"]], [], DESDE, HASTA)
        ud = pd.concat(frames)
        ext_desemp = asof(ud[ud.disponible.map(ordinal) <= t], ["estado"], DESDE, HASTA)
        ext_prec = asof(h[h.disponible.map(ordinal) <= t][["estado", "mes_dato", "disponible", "indice_precios", "precios_cambio_12m"]], ["estado"], DESDE, HASTA)
    return {"ext_tasa_mercado": ext_tasa, "ext_desempleo_estado": ext_desemp, "ext_precios_estado": ext_prec}


def validar(tablas):
    """Contrato: una fila por clave y mes, cobertura completa de estados y meses, sin vacíos en el rango útil."""
    for n, t in tablas.items():
        claves = ["estado", "mes"] if "estado" in t.columns else ["mes"]
        assert not t.duplicated(claves).any(), f"{n}: filas duplicadas"
        if "estado" in t.columns:
            assert t.estado.nunique() == 51, f"{n}: faltan estados"
        ult = t[t.mes >= 202001]
        vacios = ult.drop(columns=["mes_dato"]).isna().sum()
        assert vacios.sum() == 0, f"{n}: vacíos en 2020+: {vacios[vacios > 0].to_dict()}"
        assert t.mes.min() == DESDE and t.mes.max() == HASTA, f"{n}: rango de meses"
    print("contrato ok:", {n: len(t) for n, t in tablas.items()})


def guardar(tablas):
    for n, t in tablas.items():
        t.drop(columns=["mes_dato"]).to_csv(D / f"{n}.csv", index=False)
    print("escrito en", D)


def cargar(tablas):
    sys.path.insert(0, str(R / "tools"))
    from dbsql import run
    env = {"DATABRICKS_BUNDLE_ENGINE": "direct"}
    subprocess.run(["databricks", "fs", "mkdir", "dbfs:/Volumes/pffeat/bronze/landing/externas", "-p", "DEFAULT"], capture_output=True)
    for n in tablas:
        r = subprocess.run(["databricks", "fs", "cp", str(D / f"{n}.csv"), f"dbfs:/Volumes/pffeat/bronze/landing/externas/{n}.csv", "--overwrite", "-p", "DEFAULT"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        cols = ", ".join(f"{c}" for c in tablas[n].drop(columns=["mes_dato"]).columns)
        casts = ", ".join(f"CAST({c} AS {'STRING' if c in ('estado', 'mes') else 'DOUBLE'}) AS {c}" for c in tablas[n].drop(columns=["mes_dato"]).columns)
        run(f"CREATE OR REPLACE TABLE pffeat.bronze.{n} AS SELECT {casts} FROM read_files('/Volumes/pffeat/bronze/landing/externas/{n}.csv', format => 'csv', header => true)", show=False)
        cnt = run(f"SELECT count(*) FROM pffeat.bronze.{n}", show=False)[0][0]
        print(f"pffeat.bronze.{n}: {cnt} filas")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--descargar", action="store_true")
    ap.add_argument("--construir", action="store_true")
    ap.add_argument("--cargar", action="store_true")
    a = ap.parse_args()
    if a.descargar:
        descargar()
    if a.construir or a.cargar:
        t = construir()
        validar(t)
        guardar(t)
        if a.cargar:
            cargar(t)
