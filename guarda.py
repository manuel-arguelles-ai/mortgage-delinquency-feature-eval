"""Guarda anti-fuga para expresiones SQL de variables. Python puro: la usan build_features (Databricks) y el evaluador local.

Una variable en el mes t solo puede usar información de meses <= t. Se rechaza:
  - lead() y cualquier marco con FOLLOWING;
  - columnas que miran el futuro (contrato) y subconsultas / joins dentro de la expresión;
  - ventanas con función agregada sin ORDER BY temporal que abarcan toda la partición de un préstamo
    (incluyen filas futuras); solo se admite sin ORDER BY una partición que incluya el mes (corte transversal del mismo mes);
  - ventanas ordenadas por una columna que no es el tiempo.
"""
import re

VENTANA = re.compile(r"\bOVER\s*\(([^()]*)\)", re.I)


def revisar(expr, prohibidas, col_mes, col_idx):
    """Devuelve la lista de motivos por los que la expresión usa el futuro (vacía = aceptada)."""
    motivos = []
    malas = sorted(p for p in prohibidas if re.search(rf"\b{p}\b", expr))
    if malas:
        motivos.append(f"usa columnas que miran el futuro: {', '.join(malas)}")
    if re.search(r"\blead\s*\(", expr, re.I):
        motivos.append("usa lead()")
    if re.search(r"\bFOLLOWING\b", expr, re.I):
        motivos.append("marco de ventana con FOLLOWING")
    if re.search(r"\b(select|join)\b", expr, re.I):
        motivos.append("subconsulta o join dentro de la expresión (sin garantía temporal)")
    for cuerpo in VENTANA.findall(expr):
        u = re.sub(r"\s+", " ", cuerpo.strip())
        part = re.search(r"PARTITION BY (.*?)(?= ORDER BY | ROWS | RANGE |$)", u, re.I)
        orden = re.search(r"ORDER BY (.*?)(?= ROWS | RANGE |$)", u, re.I)
        if orden:
            cols = [c.strip().split()[0].lower() for c in orden.group(1).split(",")]
            if any(c not in (col_mes.lower(), col_idx.lower()) for c in cols):
                motivos.append(f"ventana ordenada por una columna que no es el tiempo ({orden.group(1)})")
        else:
            cols_part = [c.strip().lower() for c in part.group(1).split(",")] if part else []
            if col_mes.lower() not in cols_part:
                motivos.append("ventana sin ORDER BY sobre toda la partición del préstamo (incluye filas futuras)")
    return motivos


def expresiones_vigentes(cfg, ruta_build_features, familias=()):
    """familias: nombres a activar además de las base. Devuelve también las derivadas de esas familias."""
    import copy
    cfg = copy.deepcopy(cfg)
    for f in familias:
        cfg["features"]["familias"][f]["activa"] = True
    return _expresiones(cfg, ruta_build_features)


def _expresiones(cfg, ruta_build_features):
    """Pares (nombre, expresión) de las variables base, generados con el MISMO código que build_features (un solo dueño del dato)."""
    src = open(ruta_build_features).read()
    ini, fin = src.index('w = f"PARTITION'), src.index("cols = [(a, e) for a, e in cols if a not in")
    import sys
    ns = {"F": cfg["features"], "loan": cfg["columns"]["loan"], "idx": cfg["columns"]["month_idx"], "C": "pffeat", "guarda": sys.modules[__name__]}
    exec(src[ini:fin], ns)
    return ns["cols"]


def familias_activas(F, C):
    """Cruces externos y derivadas de las familias activas. Devuelve (joins, ext_cols, ext_variables, derivadas).
    Un único lugar donde se arma el cruce: lo usan build_features (Databricks) y la auditoría de corte T (DuckDB)."""
    joins, ext_cols, ext_vars, derivadas, vistos = [], [], [], [], set()
    for nombre, fam in F.get("familias", {}).items():
        if nombre.startswith("_") or not fam.get("activa"):
            continue
        for e in fam["externas"]:
            if e["alias"] in vistos:  # la misma serie puede servir a varias familias
                continue
            vistos.add(e["alias"])
            joins.append(f"LEFT JOIN {C}.{e['tabla']} {e['alias']} ON {e['on']}")
            for col, expr in e["columnas"].items():
                ext_cols.append(f"{expr} AS {col}")
                if e.get("variable", True):
                    ext_vars.append(col)
        derivadas += [(d["name"], d["sql"]) for d in fam["derived"]]
    return joins, ext_cols, ext_vars, derivadas
