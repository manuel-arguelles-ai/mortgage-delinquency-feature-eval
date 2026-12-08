"""Ejecuta sentencias SQL en el SQL Warehouse del workspace vía Statement API (usa el perfil del CLI).

Uso:
  python3 tools/dbsql.py "SELECT 1"
  python3 tools/dbsql.py -f archivo.sql        # sentencias separadas por ';' en su propia línea final
Variables: DBX_PROFILE (DEFAULT), DBX_WAREHOUSE (id del warehouse). Para la cuenta de Azure usada
hay que exportar AZURE_CONFIG_DIR=$HOME/<azure-config-dir>.
"""
import json
import os
import subprocess
import sys
import time

PROFILE = os.environ.get("DBX_PROFILE", "DEFAULT")
WH = os.environ.get("DBX_WAREHOUSE", "<warehouse-id>")


def api(method, path, body=None):
    cmd = ["databricks", "api", method, path, "-p", PROFILE]
    if body is not None:
        cmd += ["--json", json.dumps(body)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip() or r.stdout.strip())
    return json.loads(r.stdout)


def run(sql, show=True):
    res = api("post", "/api/2.0/sql/statements", {"warehouse_id": WH, "statement": sql, "wait_timeout": "50s", "on_wait_timeout": "CONTINUE"})
    while res["status"]["state"] in ("PENDING", "RUNNING"):
        time.sleep(3)
        res = api("get", f"/api/2.0/sql/statements/{res['statement_id']}")
    st = res["status"]
    if st["state"] != "SUCCEEDED":
        raise RuntimeError(f"{st['state']}: {st.get('error', {}).get('message', '')}\n--- {sql[:200]}")
    rows = res.get("result", {}).get("data_array", [])
    if show:
        for r in rows[:50]:
            print(*r, sep=" | ")
    return rows


def split(text):
    out, buf = [], []
    for line in text.splitlines():
        buf.append(line)
        if line.rstrip().endswith(";"):
            out.append("\n".join(buf).strip().rstrip(";"))
            buf = []
    if "".join(buf).strip():
        out.append("\n".join(buf).strip())
    return [s for s in out if s and not all(l.strip().startswith("--") or not l.strip() for l in s.splitlines())]


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "-f":
        for s in split(open(sys.argv[2]).read()):
            print(">>", s.splitlines()[0][:110])
            run(s)
    else:
        run(sys.argv[1])
