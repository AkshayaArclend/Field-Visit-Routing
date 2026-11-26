# -*- coding: utf-8 -*-
"""Nightly job for Model 4 (F19): build tomorrow's field-visit day-plans and promote them live.

Runs after Feature 1 each evening (F1 feeds the early lane). Steps: load the eligible case pool
(parquet export today, read replica in production) -> score recovery + build cluster day-plans ->
write the run -> sanity checks -> promote live (one live run per model in the shared ledger).

    python -m jobs.nightly_scoring            # parquet source + store (local, no DB)
    MODEL4_STORE=postgres MODEL4_PG_DSN=... MODEL4_SOURCE=postgres MODEL4_REPLICA_DSN=... \
        python -m jobs.nightly_scoring
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from field_visit.config import CONFIG            # noqa: E402
from field_visit.planner import build_plans, plan_summary   # noqa: E402
from field_visit.scorer import build_scorer       # noqa: E402
from field_visit.store import build_store         # noqa: E402


def load_source() -> pd.DataFrame:
    if CONFIG.source_backend == "postgres":
        import psycopg2
        q = "select * from {s}.{t}".format(s=CONFIG.replica_schema, t=CONFIG.replica_table)
        with psycopg2.connect(CONFIG.replica_dsn) as c:
            return pd.read_sql(q, c)
    path = CONFIG.source_path
    if not os.path.exists(path):
        # fall back to the full training export if the sample isn't present
        alt = os.path.join(CONFIG.model_dir, "..", "training_data", "field_visit_customers.parquet")
        path = alt if os.path.exists(alt) else path
    return pd.read_parquet(path)


def checks(stops: pd.DataFrame) -> dict:
    s = plan_summary(stops)
    s["null_probability"] = int(stops["recovery_probability"].isna().sum()) if len(stops) else 0
    s["ok"] = bool(len(stops) > 0 and s["null_probability"] == 0 and s.get("cases_in_plan", 0) > 0)
    return s


def main():
    plan_date = (dt.date.today() + dt.timedelta(days=1)).isoformat()
    scorer = build_scorer(CONFIG)
    store = build_store(CONFIG)
    src = load_source()
    print("source rows:", len(src))

    # real-visit enrichment: attach last_disposition + collector_id (from the field-visit tags) so
    # the planner's visit-outcome rules fire and plans are attributed to real collectors.
    try:
        from real_labels.build_enrichment import apply_enrichment
        src = apply_enrichment(src)
        if "last_disposition" in src.columns:
            print("enrichment: %d with a last disposition, %d with a collector"
                  % (int(src["last_disposition"].notna().sum()),
                     int(src.get("collector_id", pd.Series(dtype=object)).notna().sum())))
    except Exception as e:
        print("enrichment skipped:", str(e).splitlines()[0])

    # Model 1 -> Model 4 feed: attach the point-in-time (as-of-today) Model-1 features so the
    # MODEL4_SCORER=pointintime model (AUC 0.854) can score; harmless extra columns otherwise.
    try:
        from real_labels.build_pit_serving import apply_pit
        src = apply_pit(src)
        if "paid_to_due_weighted_6m" in src.columns:
            print("point-in-time feed: %d customers carry Model-1 features"
                  % int(pd.to_numeric(src["paid_to_due_weighted_6m"], errors="coerce").notna().sum()))
    except Exception as e:
        print("point-in-time feed skipped:", str(e).splitlines()[0])

    has_roof = any(c in src.columns for c in ("check_in_lat", "rooftop_lat"))
    route = CONFIG.route_mode == "on" or (CONFIG.route_mode == "auto" and has_roof)
    print("routing:", "ON (rooftop coords)" if route else "OFF (cluster-first)")

    # rule+fuzzy TEXT geocoding: rescue customers with no pincode point (geo_level=none) by
    # resolving a locality from the address text (exact match, then fuzzy). On by default; a no-op
    # if the gazetteer / rapidfuzz are missing. Chosen over an LLM after a measured bake-off.
    if os.environ.get("MODEL4_TEXT_GEOCODE", "on").strip().lower() in ("1", "on", "true", "yes"):
        try:
            from geo.geocode import fill_missing_coords
            before = int((src.get("geo_level").astype(str) == "none").sum()) if "geo_level" in src else 0
            src = fill_missing_coords(src)
            resc = int(src.get("text_geocoded", pd.Series(dtype=bool)).sum())
            print("text-geocode rescue: %d of %d no-location customers resolved to a locality"
                  % (resc, before))
        except Exception as e:
            print("text-geocode skipped:", str(e).splitlines()[0])

    run_id = store.start_run(scorer.version, note="nightly day-plan build for %s" % plan_date)
    stops = build_plans(src, scorer, plan_date=plan_date,
                        max_doors=CONFIG.max_doors_per_collector,
                        max_clusters=CONFIG.max_clusters_per_collector,
                        min_cluster_ecv=CONFIG.min_cluster_ecv, route=route)
    n = store.write_scores(run_id, stops)
    chk = checks(stops)
    status = "SUCCEEDED" if chk["ok"] else "FAILED"
    store.finish_run(run_id, status, n, checks=chk)
    print("run %d %s rows=%d checks=%s" % (run_id, status, n, chk))

    if status == "SUCCEEDED" and CONFIG.auto_promote:
        store.set_live(run_id)
        print("promoted run %d live" % run_id)
    elif status != "SUCCEEDED":
        print("checks failed - previous run stays live")
    return run_id


if __name__ == "__main__":
    main()
