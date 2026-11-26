# -*- coding: utf-8 -*-
"""
Model 4 (F19, AI-Optimised Field-Visit Routing & Allocation) - local database setup (one command).

Mirrors Model 3's setup. Same three databases Models 1-3 use:
  collections            source of truth. Holds public.field_visit_customers (the case book).
                         AI has NO access.
  replica_collections    read replica. AI reads it read-only. Same table loaded here.
  ai_scoring             the AI database. Model 4 writes to its OWN schema `ai_routing`
                         (the F19 "ai-routing" service group in the system design), independent of
                         Model 1 `ai`, Model 2, and Model 3 `ai_contactability`, so its live-run
                         switch never collides.

Roles ai_model / ai_reader are shared with Models 1-3.

  FLOW: collections -> replica_collections -> nightly job reads field_visit_customers (ai_model) ->
        writes ai_scoring.ai_routing.visit_plan_stops (+ visit_plans) -> API reads the live view.

RUN (PowerShell):
  $env:PGHOST="localhost"; $env:PGPORT="5433"
  $env:PGUSER="postgres";  $env:PGPASSWORD="<your postgres password>"
  cd "A_Field_Visit\field_visit_service"
  python db_setup\setup_databases.py            # add --dry-run to preview, --verify to prove perms
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd

HOST = os.environ.get("PGHOST", "localhost"); PORT = os.environ.get("PGPORT", "5433")
USER = os.environ.get("PGUSER", "postgres"); PASSWORD = os.environ.get("PGPASSWORD", "")
AI_MODEL_PW = os.environ.get("AI_MODEL_PW", "ai_model_local")
AI_READER_PW = os.environ.get("AI_READER_PW", "ai_reader_local")

DB_SOURCE, DB_REPLICA, DB_AI = "collections", "replica_collections", "ai_scoring"
AI_SCHEMA = os.environ.get("MODEL4_PG_SCHEMA", "ai_routing")

_SVC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # field_visit_service/
SCHEMA_SQL = os.path.join(_SVC, "sql", "001_ai_schema.sql")          # single source of truth
DATASET = os.environ.get("MODEL4_DATASET",
                         os.path.join(_SVC, "training_data", "field_visit_customers.parquet"))
SOURCE_TABLE = os.environ.get("MODEL4_REPLICA_TABLE", "field_visit_customers")


def log(m): print(m, flush=True)
def _lit(s): return "'" + str(s).replace("'", "''") + "'"


def pg_type(dtype):
    s = str(dtype)
    if s.startswith(("int", "Int", "uint")): return "bigint"
    if s.startswith(("float", "Float")): return "double precision"
    if s in ("bool", "boolean"): return "boolean"
    if s.startswith("datetime"): return "timestamp"
    return "text"


def ddl_for(table, df):
    cols = ",\n  ".join('"%s" %s' % (c, pg_type(t)) for c, t in zip(df.columns, df.dtypes))
    return 'create table public."%s" (\n  %s\n);' % (table, cols)


def copy_df(cur, table, df):
    import io
    buf = io.StringIO(); df.to_csv(buf, index=False, header=True, na_rep="", lineterminator="\n"); buf.seek(0)
    cols = ", ".join('"%s"' % c for c in df.columns)
    cur.copy_expert('copy public."%s" (%s) from stdin with (format csv, header true, null \'\')'
                    % (table, cols), buf)


def connect(db):
    import psycopg2
    return psycopg2.connect(host=HOST, port=PORT, user=USER, password=PASSWORD, dbname=db)


def db_exists(cur, name):
    cur.execute("select 1 from pg_database where datname=%s", (name,)); return cur.fetchone() is not None


def ensure_dbs_roles():
    log("\n[1/5] databases and roles")
    conn = connect("postgres"); conn.autocommit = True; cur = conn.cursor()
    for n, note in [(DB_SOURCE, "source of truth"), (DB_REPLICA, "read replica"), (DB_AI, "AI output")]:
        if db_exists(cur, n): log("      %-20s exists" % n)
        else: cur.execute('create database "%s"' % n); log("      created %s (%s)" % (n, note))
    for role, pw in [("ai_model", AI_MODEL_PW), ("ai_reader", AI_READER_PW)]:
        cur.execute("select 1 from pg_roles where rolname=%s", (role,))
        if not cur.fetchone():
            cur.execute("create role %s login password %s" % (role, _lit(pw))); log("      created role %s" % role)
        else:
            cur.execute("alter role %s login password %s" % (role, _lit(pw))); log("      role %s exists (pw reset)" % role)
    cur.close(); conn.close()


def load_source(db, df):
    log("\n      loading %s (%d rows x %d cols) into %s" % (SOURCE_TABLE, len(df), df.shape[1], db))
    conn = connect(db); cur = conn.cursor(); t0 = time.time()
    cur.execute('drop table if exists public."%s" cascade' % SOURCE_TABLE)
    cur.execute(ddl_for(SOURCE_TABLE, df)); copy_df(cur, SOURCE_TABLE, df); conn.commit()
    log("        done (%.1fs)" % (time.time() - t0)); cur.close(); conn.close()


def build_ai():
    log("\n[4/5] ai schema '%s' + tables (from sql/001_ai_schema.sql)" % AI_SCHEMA)
    ddl = open(SCHEMA_SQL, encoding="utf-8").read()
    conn = connect(DB_AI); cur = conn.cursor()
    cur.execute(ddl); conn.commit()        # creates schema ai_routing, tables, live view, ai-grants
    log("      model_versions, scoring_runs, visit_plans, visit_plan_stops (+ live view)")
    cur.close(); conn.close()


def grants():
    log("\n[5/5] source/replica grants (least privilege; ai-schema grants are in the sql file)")
    # collections: AI has NO access
    conn = connect(DB_SOURCE); conn.autocommit = True; cur = conn.cursor()
    cur.execute("revoke all on database %s from ai_model, ai_reader" % DB_SOURCE)
    log("      %s: AI has NO access" % DB_SOURCE); cur.close(); conn.close()
    # replica: ai_model = READ-ONLY
    conn = connect(DB_REPLICA); conn.autocommit = True; cur = conn.cursor()
    cur.execute("revoke all on database %s from ai_reader" % DB_REPLICA)
    cur.execute("grant connect on database %s to ai_model" % DB_REPLICA)
    cur.execute("revoke create on schema public from public")
    cur.execute("revoke create on schema public from ai_model")
    cur.execute("grant usage on schema public to ai_model")
    cur.execute("grant select on all tables in schema public to ai_model")
    cur.execute("alter default privileges in schema public grant select on tables to ai_model")
    log("      %s: ai_model = READ-ONLY" % DB_REPLICA); cur.close(); conn.close()
    # ai db: just make sure both roles can connect (table grants come from the sql file)
    conn = connect(DB_AI); conn.autocommit = True; cur = conn.cursor()
    cur.execute("grant connect on database %s to ai_model, ai_reader" % DB_AI)
    log("      %s: ai_model=READ-WRITE (schema %s), ai_reader=READ-ONLY" % (DB_AI, AI_SCHEMA))
    cur.close(); conn.close()


def verify():
    import psycopg2
    ok = True
    def rc(role, pw, db): return psycopg2.connect(host=HOST, port=PORT, user=role, password=pw, dbname=db)
    def check(desc, fn, expect_fail=False):
        nonlocal ok
        try:
            fn(); res = "FAIL (allowed!)" if expect_fail else "OK"
            if expect_fail: ok = False
        except Exception as e:
            res = "OK (blocked)" if expect_fail else "FAIL: %s" % str(e).splitlines()[0]
            if not expect_fail: ok = False
        log("   [%s] %s" % (res, desc))
    log("\nVERIFY:")
    check("ai_model reads replica.%s" % SOURCE_TABLE,
          lambda: rc("ai_model", AI_MODEL_PW, DB_REPLICA).cursor().execute('select count(*) from public."%s"' % SOURCE_TABLE))
    check("ai_model BLOCKED from collections", lambda: rc("ai_model", AI_MODEL_PW, DB_SOURCE), expect_fail=True)
    def w():
        c = rc("ai_model", AI_MODEL_PW, DB_AI); cur = c.cursor()
        cur.execute("insert into %s.scoring_runs (model, model_version, note) values "
                    "('field_visit','_probe','v') returning run_id" % AI_SCHEMA)
        cur.fetchone(); c.rollback(); c.close()
    check("ai_model writes %s.scoring_runs" % AI_SCHEMA, w)
    check("ai_reader reads %s live view" % AI_SCHEMA,
          lambda: rc("ai_reader", AI_READER_PW, DB_AI).cursor().execute("select count(*) from %s.visit_plan_stops_live" % AI_SCHEMA))
    def wr():
        c = rc("ai_reader", AI_READER_PW, DB_AI); cur = c.cursor()
        cur.execute("insert into %s.scoring_runs (model, model_version) values ('field_visit','_probe')" % AI_SCHEMA)
        c.commit(); c.close()
    check("ai_reader BLOCKED from writing", wr, expect_fail=True)
    log("\nVERIFY: %s" % ("ALL PASSED" if ok else "SOME FAILED")); return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify: return verify()
    if not os.path.exists(DATASET): log("MISSING dataset: %s" % DATASET); return 2
    log("reading dataset: %s" % DATASET)
    df = pd.read_parquet(DATASET) if DATASET.endswith(".parquet") else pd.read_csv(DATASET, dtype=str, low_memory=False)
    log("  %s: %d rows x %d cols" % (SOURCE_TABLE, len(df), df.shape[1]))
    if a.dry_run:
        log("\n--- source DDL preview ---\n" + ddl_for(SOURCE_TABLE, df)[:600] + "\n  ...")
        log("\n--- ai schema ---\n  %s (from %s)" % (AI_SCHEMA, os.path.basename(SCHEMA_SQL)))
        log("\nDRY RUN: nothing touched."); return 0
    if not PASSWORD or PASSWORD.strip().startswith("<"):
        log('\nERROR: set $env:PGPASSWORD to your real postgres password.'); return 2
    try:
        connect("postgres").close()
    except Exception as e:
        log("\nERROR: cannot reach Postgres at %s:%s - %s" % (HOST, PORT, str(e).splitlines()[0])); return 2
    t0 = time.time()
    ensure_dbs_roles()
    log("\n[2/5] load into %s" % DB_SOURCE); load_source(DB_SOURCE, df)
    log("\n[3/5] load SAME into %s (replica)" % DB_REPLICA); load_source(DB_REPLICA, df)
    build_ai(); grants()
    base = "postgresql://%%s:%%s@%s:%s/%%s" % (HOST, PORT)
    log("\nDONE in %.0fs. Connection strings:" % (time.time() - t0))
    log("  Nightly job:  MODEL4_STORE=postgres MODEL4_SOURCE=replica MODEL4_PG_SCHEMA=%s" % AI_SCHEMA)
    log("    MODEL4_PG_DSN=%s" % (base % ("ai_model", AI_MODEL_PW, DB_AI)))
    log("    MODEL4_REPLICA_DSN=%s" % (base % ("ai_model", AI_MODEL_PW, DB_REPLICA)))
    log("  API:  MODEL4_PG_DSN=%s  MODEL4_PG_SCHEMA=%s" % (base % ("ai_reader", AI_READER_PW, DB_AI), AI_SCHEMA))
    return 0


if __name__ == "__main__":
    sys.exit(main())
