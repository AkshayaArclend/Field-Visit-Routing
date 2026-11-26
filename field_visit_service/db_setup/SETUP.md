# Model 4 DB setup (consolidated ai_scoring)

Model 4 writes into the **same consolidated `ai_scoring` database** as Models 1–3, using the
`model = 'field_visit'` lane in the shared `scoring_runs` ledger. There is no separate database.

## 1. Apply the schema

```bash
psql -d ai_scoring -f ../sql/001_ai_schema.sql
```

This creates (IF NOT EXISTS) the shared `scoring_runs` / `model_versions` ledger, the
`visit_plans` header and `visit_plan_stops` tables, the `visit_plan_stops_live` view, and grants
least privilege to `ai_model` (write) and `ai_reader` (read-only).

## 2. Roles (already created by the Models 1–3 consolidation)

- `ai_model`  — writes `ai_scoring` (nightly job). Password `ai_model_local` locally.
- `ai_reader` — read-only on the live views (the API). Password `ai_reader_local` locally.

If they do not exist yet, create them as in the Model 3 `db_setup/setup_databases.py`, then
re-run step 1.

## 3. Source table (replica)

The nightly job reads eligible cases from `public.field_visit_customers` on the read replica
(`MODEL4_REPLICA_*`). Load the `field_visit_customers` export into that table, or run the job
against the parquet export (`MODEL4_SOURCE_PATH=...`) with no DB at all.

## 4. Build + promote a run

```bash
MODEL4_STORE=postgres MODEL4_PG_DSN="postgresql://ai_model:ai_model_local@localhost:5433/ai_scoring" \
  MODEL4_SOURCE=postgres MODEL4_REPLICA_DSN="postgresql://ai_reader:ai_reader_local@localhost:5433/ai_scoring" \
  python -m jobs.nightly_scoring
```

One live run per model is enforced by a partial unique index, so promoting a new Model 4 run
never touches Models 1–3.
