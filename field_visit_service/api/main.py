# -*- coding: utf-8 -*-
"""visit-plan-service (F19 - AI-Optimised Field-Visit Routing & Allocation), Model 4.

Serves the nightly day-plans to the collector app and supervisor screen, and scores a case
on demand. The nightly job (jobs/nightly_scoring.py) builds per-collector plans; these read
routes serve the live run. Matches the visit-plan-service in the AI system-design diagram.

    GET  /ai/visit-plans/me?territory=&date=      the collector's ordered day-plan
    GET  /ai/visit-plans?collectorId=&date=       a supervisor view of one collector/territory
    POST /ai/visit-plans/{plan}/skips             log skipped stops (+ reason)
    GET  /ai/visit-plans/worklist                 highest-ECV in-plan cases first
    GET  /ai/visit-plans/cases/{case_id}          one case's recommendation
    POST /ai/visit-plans/cases/bulk               up to N case ids
    GET  /ai/visit-plans/summary                  counts by band + planned recovery
    GET  /ai/visit-plans/runs/live                which run is being served
    GET  /ai/visit-plans/raw                      raw full plan-stop records
    POST /ai/visit-plans/predict                  live recovery prediction (rich response)
    GET  /ai/models/visit                         model card
    GET  /health /ready /config
"""
from __future__ import annotations

import datetime as dt
import os
import sys
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from field_visit.config import CONFIG                 # noqa: E402
from field_visit.scorer import build_scorer           # noqa: E402
from field_visit.store import build_store             # noqa: E402

STORE = build_store(CONFIG)
SCORER = build_scorer(CONFIG)

app = FastAPI(title="visit-plan-service (F19)", version="1.0.0",
              description="Model 4: field-visit recovery score + cluster-based day-plan allocation.")
plans = APIRouter(prefix=CONFIG.base_path)
models = APIRouter(prefix=CONFIG.models_path)


# ------------------------------------------------------------------ schemas
class BulkRequest(BaseModel):
    ids: List[str] = Field(..., min_length=1)
    by: str = "case_id"


class SkipRequest(BaseModel):
    case_ids: List[str] = Field(..., min_length=1)
    reason: str = "skipped by collector"


class LivePredictRequest(BaseModel):
    inputs: dict = Field(..., description="Case feature values by name (dpd_est_max, "
        "days_since_last_payment, emi_total, arrears_est, promise_kept_rate, dpd_bucket_est, "
        "state, geo_level, ...). Any feature you omit is filled from a typical eligible case.")
    customer_id: Optional[str] = None
    case_id: Optional[str] = None
    as_of: Optional[str] = None


class BatchCustomer(BaseModel):
    customer_id: Optional[str] = None
    case_id: Optional[str] = None
    inputs: dict = Field(default_factory=dict)


class BatchPredictRequest(BaseModel):
    customers: List[BatchCustomer] = Field(..., min_length=1,
        description="Many customers at once; each is {customer_id, case_id, inputs:{...}}. "
                    "The service scores every one and returns them RANKED by visit priority (ECV).")
    route: bool = Field(default=True, description="Also build a geographic visit SEQUENCE: resolve "
        "each customer to a coordinate (provided best_lat/lon -> pin centroid -> district centroid) "
        "and order the stops to minimise travel. Needs pin or coordinates; score/ranking do not.")


class RunInfo(BaseModel):
    run_id: int; model_version: str; status: str; row_count: int
    started_at: Optional[str] = None; finished_at: Optional[str] = None
    age_hours: Optional[float] = None; stale: Optional[bool] = None


# ------------------------------------------------------------------ helpers
def _live_or_503():
    live = STORE.live_run()
    if live is None: raise HTTPException(status_code=503, detail="no live plan run")
    return live


def _age_hours(live):
    ts = live.get("finished_at") or live.get("started_at")
    if not ts: return None
    if isinstance(ts, str): ts = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if ts.tzinfo is None: ts = ts.replace(tzinfo=dt.timezone.utc)
    return (dt.datetime.now(dt.timezone.utc) - ts).total_seconds() / 3600.0


# ------------------------------------------------------------------ plan routes
@plans.get("/me", summary="The collector's ordered day-plan (by territory)")
def my_plan(territory: str = Query(..., description="state|district|pin territory key"),
            date: Optional[str] = Query(None)):
    _live_or_503()
    rows = STORE.plan_for(territory, plan_date=date)
    return {"territory": territory, "date": date, "stops": len(rows), "plan": rows}


@plans.get("", summary="Supervisor view of one collector/territory")
def collector_plan(collectorId: str = Query(..., description="territory key (collector->territory is external)"),
                   date: Optional[str] = Query(None)):
    _live_or_503()
    rows = STORE.plan_for(collectorId, plan_date=date)
    return {"collectorId": collectorId, "date": date, "stops": len(rows), "plan": rows}


@plans.post("/{plan}/skips", summary="Log skipped stops for a plan/territory")
def skips(plan: str, req: SkipRequest):
    # v1: acknowledge + echo; persistence of skips is a write-path to add with the collector app
    return {"plan": plan, "skipped": req.case_ids, "reason": req.reason,
            "note": "recorded (v1 echo); wire to a visit_plan_skips table with the collector app"}


@plans.get("/worklist", summary="Highest-ECV in-plan cases first")
def worklist(band: Optional[str] = Query(None), limit: int = Query(50, ge=1, le=1000),
             all_cases: bool = Query(False, description="include cases not in a day-plan")):
    _live_or_503()
    return STORE.worklist(band=band, limit=limit, in_plan_only=not all_cases)


@plans.get("/summary", summary="Counts by band + planned expected recovery")
def summary():
    _live_or_503(); return STORE.summary()


@plans.get("/runs/live", response_model=RunInfo, summary="Which run is being served")
def live_run():
    live = _live_or_503(); age = _age_hours(live)
    return RunInfo(run_id=live["run_id"], model_version=live["model_version"], status=live["status"],
                   row_count=live.get("row_count", 0), started_at=str(live.get("started_at")),
                   finished_at=str(live.get("finished_at")), age_hours=None if age is None else round(age, 2),
                   stale=None if age is None else age > CONFIG.stale_after_hours)


@plans.post("/cases/bulk", summary="Recommendations for up to N case ids")
def cases_bulk(req: BulkRequest):
    if len(req.ids) > CONFIG.max_bulk_ids:
        raise HTTPException(status_code=400, detail="too many ids")
    live = _live_or_503()
    ids = list(dict.fromkeys(req.ids))
    rows = STORE.get_scores(ids, by=req.by)
    found = {str(r.get(req.by)) for r in rows}
    return {"run_id": live["run_id"], "requested": len(ids), "found": len(rows),
            "missing": [i for i in ids if i not in found], "cases": rows}


@plans.get("/cases/{case_id}", summary="One case's recommendation")
def case_score(case_id: str):
    _live_or_503()
    rows = STORE.get_scores([case_id], by="case_id")
    if not rows: raise HTTPException(status_code=404, detail="no plan row for case %s" % case_id)
    return rows[0]


@plans.get("/raw", summary="Raw full plan-stop records (every field) for the live run")
def raw(ids: Optional[str] = Query(None, description="Comma-separated ids; omit for all (up to limit)."),
        by: str = Query("case_id", description="case_id | customer_id | territory"),
        limit: int = Query(100, ge=1, le=10000)):
    live = STORE.live_run()
    if live is None:
        raise HTTPException(status_code=503, detail="no live plan run")
    if ids:
        id_list = [s.strip() for s in ids.split(",") if s.strip()]
        rows = STORE.get_scores(id_list, by=by)
    else:
        rows = STORE.raw_all(limit=limit)
    return {"run_id": live.get("run_id"), "model_version": live.get("model_version"),
            "by": by, "count": len(rows), "stops": rows}


def _with_pit(inputs: dict, customer_id) -> dict:
    """For a KNOWN customer, pull their point-in-time Model-1 features from the feed so the 0.854
    model scores them without the caller typing 54 behavioural features. Caller-provided values win;
    an unknown/ad-hoc customer just keeps their inputs (scorecard fallback). Never raises."""
    if not customer_id:
        return inputs
    try:
        from real_labels.build_pit_serving import pit_features_for
        feed = pit_features_for(customer_id)
    except Exception:
        feed = {}
    if not feed:
        return inputs
    merged = dict(feed)
    merged.update({k: v for k, v in (inputs or {}).items() if v is not None and v != ""})
    return merged


@plans.post("/predict", summary="Live field-visit recovery prediction - raw JSON body, rich response")
def predict_live(req: LivePredictRequest):
    """Send the case as a raw JSON body ({customer_id, case_id, as_of, inputs:{...}}). The CatBoost
    recovery model runs in-process, fills any feature you omit from a typical eligible case, and
    returns the full breakdown: recovery-probability + score, band + next step, the two-lane
    Expected Collectible Value, SHAP reasons & drivers, case / location context, band ladder,
    compared-to-typical, and what-if."""
    from field_visit.explain import build_rich_response
    if not req.inputs:
        raise HTTPException(status_code=400, detail="inputs is required")
    return build_rich_response(SCORER, _with_pit(req.inputs, req.customer_id),
                               customer_id=req.customer_id, case_id=req.case_id, as_of=req.as_of)


@plans.post("/predict/batch", summary="Score MANY customers at once -> ranked by visit priority (ECV)")
def predict_batch(req: BatchPredictRequest):
    """Send several customers ({customers:[{customer_id, case_id, inputs:{...}}, ...]}). The service
    runs the FULL single-customer analysis on each one (identical to /predict - recovery
    probability + score, band + nextStep, two-lane ECV, SHAP reasons & drivers, inputsReceived,
    contact, case/location, band ladder, compared-to-typical, what-if) and then RANKS them by
    priority (ECV desc), adding priorityRank to each. So every customer here is exactly what the
    single endpoint returns, plus its place in the visit order. Any feature omitted is filled from
    a typical case. This is the fleet view; /predict is the same thing for one customer."""
    from field_visit.explain import build_rich_response
    rows = req.customers
    if len(rows) > CONFIG.max_bulk_ids:
        raise HTTPException(status_code=400, detail="too many customers (max %d)" % CONFIG.max_bulk_ids)
    results = []
    for i, c in enumerate(rows):
        cid = c.customer_id or c.case_id or ("row-%d" % (i + 1))
        resp = build_rich_response(SCORER, _with_pit(dict(c.inputs or {}), c.customer_id),
                                   customer_id=cid, case_id=c.case_id, as_of=None)
        results.append(resp)
    # rank by Expected Collectible Value (recovery_probability x amount) - the visit priority
    results.sort(key=lambda r: r.get("expectedCollectibleValue", {}).get("ecv", 0), reverse=True)
    for rank, r in enumerate(results, 1):
        r["priorityRank"] = rank

    routing = None
    if req.route:
        routing = _route_batch(results)

    return {"count": len(results),
            "rankedBy": "expectedCollectibleValue (recovery_probability x amount_base)",
            "model": SCORER.version,
            "note": "priorityRank = value order (ECV, from money/behaviour); visitRoute.stopSequence "
                    "= geographic order (from pin/coordinates). Each customer is the full /predict detail.",
            "routing": routing,
            "customers": results}


def _route_batch(results):
    """Resolve each customer to a coordinate and sequence the stops to minimise travel.
    Attaches a `visitRoute` block to each customer response; returns a routing summary."""
    from geo.centroids import get_resolver
    from field_visit.routing import optimise_route, travel_time_matrix
    res = get_resolver()
    coords, prize, idx = [], [], []
    for i, r in enumerate(results):
        got = res.resolve(r.get("inputsReceived", {}))
        if got:
            r["visitRoute"] = {"coordSource": got[2], "lat": round(got[0], 5), "lon": round(got[1], 5),
                               "stopSequence": None, "etaMin": None, "routeLegMin": None}
            coords.append((got[0], got[1])); prize.append(r["expectedCollectibleValue"]["ecv"]); idx.append(i)
        else:
            r["visitRoute"] = {"coordSource": "unresolved", "stopSequence": None,
                               "note": "no pin/coordinate - cannot place on the route"}
    if len(coords) < 1:
        return {"routable": 0, "note": "no customer had a usable pin/coordinate"}
    out = optimise_route(coords, prize, max_stops=min(14, len(coords)))
    order = out["order"]
    depot = out.get("depot")
    pts = [depot] + [coords[o] for o in order]
    M = travel_time_matrix(pts)
    cum = 0.0
    for seq, o in enumerate(order, start=1):
        leg = int(M[seq - 1, seq])
        cum += leg + (15.0 if seq > 1 else 0.0)
        r = results[idx[o]]
        r["visitRoute"].update({"stopSequence": seq, "routeLegMin": leg, "etaMin": int(round(cum))})
    return {"routable": len(coords), "stops": out["stops"], "travel_min": out["travel_min"],
            "note": "stops sequenced to minimise two-wheeler travel; etaMin = minutes from shift start."}


@models.get("/visit", summary="Visit recovery model card")
def model_card():
    m = SCORER.meta or {}
    metrics = {k: m[k] for k in ("cv_auc", "cv_pr_auc", "cv_brier", "cv_top_decile_lift",
                                 "cv_method", "base_recovery_rate", "n_train", "n_loans") if k in m}
    learner = m.get("learner")
    if not learner and CONFIG.scorer_kind == "pointintime":
        learner = "point-in-time CatBoost on Model-1 features (as-of the visit date); scorecard fallback"
    return {"model": m.get("model", "visit-recovery"), "version": SCORER.version,
            "scorer_kind": CONFIG.scorer_kind, "learner": learner,
            "n_features": m.get("n_features", len(SCORER.feats)), "signals": SCORER.feats,
            "feature_source": m.get("feature_source"),
            "bands": getattr(SCORER, "bands", None) or m.get("bands"),
            "band_recovery_rates": m.get("band_recovery_rates"),
            "metrics": metrics or m.get("test_metrics"),
            "label_note": m.get("label_note") or m.get("serving_note"),
            "leakage_controls": m.get("leakage_controls"),
            # the full model ladder (independent of which is live) for the UI
            "ladder": [
                {"name": "scorecard", "desc": "transparent rule-based, no training (zero-dep default + fallback)", "auc": 0.70},
                {"name": "catboost", "desc": "field-visit features, trained on real outcomes", "auc": 0.768},
                {"name": "pointintime", "desc": "Model-1 features as-of the visit date — strongest, now live", "auc": 0.854},
            ]}


app.include_router(plans); app.include_router(models)


@app.get("/health")
def health():
    return {"status": "UP", "service": "visit-plan-service", "feature": "F19",
            "model": SCORER.version}


@app.get("/ready")
def ready():
    live = STORE.live_run()
    if live is None: raise HTTPException(status_code=503, detail="no live plan run")
    age = _age_hours(live); stale = age is not None and age > CONFIG.stale_after_hours
    body = {"status": "DEGRADED" if stale else "UP", "run_id": live["run_id"],
            "row_count": live.get("row_count", 0), "age_hours": None if age is None else round(age, 2),
            "stale": stale}
    if stale: raise HTTPException(status_code=503, detail=body)
    return body


@app.get("/config")
def config(): return CONFIG.describe()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=CONFIG.port)
