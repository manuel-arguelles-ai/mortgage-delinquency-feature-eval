"""Resumen de una corrida del job: estado por tarea. Uso: python3 tools/run_status.py <run_id> [--wait]"""
import json
import subprocess
import sys
import time

run_id, wait = sys.argv[1], "--wait" in sys.argv
while True:
    r = json.loads(subprocess.run(["databricks", "jobs", "get-run", run_id, "-p", "DEFAULT", "-o", "json"], capture_output=True, text=True, check=True).stdout)
    st = r["state"]
    print(f"run {run_id}: {st.get('life_cycle_state')} {st.get('result_state', '')} {st.get('state_message', '')[:120]}")
    for t in r.get("tasks", []):
        s = t["state"]
        dur = (t.get("execution_duration") or 0) // 1000
        print(f"  {t['task_key']:18s} {s.get('life_cycle_state', ''):12s} {s.get('result_state', ''):10s} {dur:4d}s {s.get('state_message', '')[:100]}")
    if not wait or st.get("life_cycle_state") in ("TERMINATED", "INTERNAL_ERROR", "SKIPPED"):
        break
    time.sleep(30)
    print("---")
