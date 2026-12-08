"""Error de una tarea. Uso: python3 tools/task_error.py <run_id> <task_key>"""
import json, subprocess, sys
r = json.loads(subprocess.run(["databricks", "jobs", "get-run", sys.argv[1], "-p", "DEFAULT", "-o", "json"], capture_output=True, text=True, check=True).stdout)
tid = [t["run_id"] for t in r["tasks"] if t["task_key"] == sys.argv[2]][0]
d = json.loads(subprocess.run(["databricks", "jobs", "get-run-output", str(tid), "-p", "DEFAULT", "-o", "json"], capture_output=True, text=True, check=True).stdout)
print((d.get("error") or "")[:1200])
tr = d.get("error_trace") or ""
print(tr[:1500] if "Traceback" in tr or len(tr) < 1500 else tr[:800])
