"""Prueba de corte T desplazado: una variable del mes t solo puede depender de datos hasta t.

Se calcula la variable sobre los datos completos y sobre los datos truncados en T; las filas con mes <= T deben coincidir
exactamente. Si una variable usa el futuro, el truncamiento la cambia. Motor: DuckDB (misma sintaxis de ventanas que Spark SQL
para las expresiones del proyecto); es un chequeo de lógica temporal, no de rendimiento.
`vista(T)` devuelve el SQL de la tabla visible con información hasta T (T=None: todo).
"""
import math


def _dif(a, b):
    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        return math.inf
    if isinstance(a, str) or isinstance(b, str):
        return 0.0 if a == b else math.inf
    if isinstance(a, float) and math.isnan(a) and isinstance(b, float) and math.isnan(b):
        return 0.0
    return abs(float(a) - float(b))


def auditar(con, exprs, Ts, vista, loan="id_prestamo", mes="mes"):
    """Devuelve {nombre: [(T, filas_comparadas, max_abs_dif), ...]}."""
    sel = ", ".join(f"({e}) AS v{i}" for i, (_, e) in enumerate(exprs))
    completo = {(r[0], r[1]): r[2:] for r in con.execute(f"SELECT {loan}, {mes}, {sel} FROM ({vista(None)})").fetchall()}
    out = {n: [] for n, _ in exprs}
    for T in Ts:
        filas = con.execute(f"SELECT {loan}, {mes}, {sel} FROM ({vista(T)}) WHERE {mes} <= '{T}'").fetchall()
        mx = [0.0] * len(exprs)
        for r in filas:
            ref = completo[(r[0], r[1])]
            for i in range(len(exprs)):
                d = _dif(ref[i], r[2 + i])
                if d > mx[i]:
                    mx[i] = d
        for i, (n, _) in enumerate(exprs):
            out[n].append((T, len(filas), mx[i]))
    return out
