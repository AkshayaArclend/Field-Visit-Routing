# -*- coding: utf-8 -*-
"""One command to get the Model 4 (Field-Visit Routing, F19) demo running.

    python demo/start_demo.py

Ensures a live scored run (building one from the bundled book if needed), then starts the API on
the local file store - no database, nothing to fail in front of an audience.
"""
from __future__ import annotations
import os, socket, subprocess, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # field_visit_service/
sys.path.insert(0, HERE)
os.environ.setdefault("MODEL4_STORE", "parquet")
os.environ.setdefault("MODEL4_SOURCE", "parquet")
os.environ.setdefault("MODEL4_ROUTE", "on")
from field_visit.config import CONFIG       # noqa: E402
from field_visit.store import build_store    # noqa: E402


def ensure_scored():
    live = build_store(CONFIG).live_run()
    if live and live.get("row_count", 0) > 0:
        print("live run present: run %d, %d cases" % (live["run_id"], live["row_count"])); return
    print("no live run - building one from the bundled book once (a few seconds)...")
    subprocess.check_call([sys.executable, "-m", "jobs.nightly_scoring"], cwd=HERE)


def free_port(p):
    for port in [p] + list(range(p + 1, p + 20)):
        s = socket.socket()
        try:
            s.bind(("0.0.0.0", port)); s.close(); return port
        except OSError:
            s.close()
    return p


def main():
    print("=" * 60); print("  Model 4 (F19 Field-Visit Routing) - demo"); print("=" * 60)
    ensure_scored()
    port = free_port(int(os.environ.get("MODEL4_PORT", "8111")))
    os.environ["MODEL4_PORT"] = str(port)
    url = "http://localhost:%d" % port
    print("\n" + "=" * 60); print("  API on: %s" % url); print("=" * 60)
    print("  docs            : %s/docs" % url)
    print("  summary         : %s/ai/visit-plans/summary" % url)
    print("  worklist        : %s/ai/visit-plans/worklist?limit=20" % url)
    print("  press Ctrl+C to stop\n")
    os.chdir(HERE)
    subprocess.call([sys.executable, "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", str(port)])


if __name__ == "__main__":
    sys.exit(main())
