# -*- coding: utf-8 -*-
"""Smoke tests for the visit-plan-service (Model 4, F19).

Runs against the local parquet store. If no live run exists yet, builds one from the sample
first. No DB required.
"""
import os
import sys

import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from field_visit.config import CONFIG
from field_visit.planner import build_plans, plan_summary
from field_visit.scorer import build_scorer
from field_visit.store import build_store


def _ensure_live_run():
    store = build_store(CONFIG)
    if store.live_run() is not None:
        return
    scorer = build_scorer(CONFIG)
    src = pd.read_parquet(CONFIG.source_path)
    rid = store.start_run(scorer.version, note="test")
    stops = build_plans(src, scorer, plan_date="2026-11-16", max_doors=14, max_clusters=2)
    n = store.write_scores(rid, stops)
    store.finish_run(rid, "SUCCEEDED", n, checks=plan_summary(stops))
    store.set_live(rid)


_ensure_live_run()
from api.main import app   # noqa: E402  (import after a live run exists)

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["feature"] == "F19"


def test_summary_has_cases():
    r = client.get("/ai/visit-plans/summary")
    assert r.status_code == 200
    assert r.json()["total_cases"] > 0


def test_model_card():
    r = client.get("/ai/models/visit")
    assert r.status_code == 200
    assert r.json()["version"].startswith("visit-recovery-")


def test_worklist_sorted_by_ecv():
    r = client.get("/ai/visit-plans/worklist?limit=20")
    rows = r.json()
    assert r.status_code == 200 and len(rows) > 0
    ecvs = [x["ecv"] for x in rows]
    assert ecvs == sorted(ecvs, reverse=True)


def test_predict_rich():
    body = {"customer_id": "T1", "case_id": "CN-T-1",
            "inputs": {"dpd_bucket_est": "31-60", "dpd_est_max": 45,
                       "days_since_last_payment": 20, "emi_total": 8500, "arrears_est": 17000,
                       "promise_kept_rate": 0.5, "state": "Bihar", "geo_level": "pin"}}
    r = client.post("/ai/visit-plans/predict", json=body)
    assert r.status_code == 200
    d = r.json()
    assert 0.0 <= d["recoveryProbability"] <= 1.0
    assert d["band"] in ("High", "Medium", "Low")
    assert d["expectedCollectibleValue"]["lane"] in ("early", "npa")
    assert d["expectedCollectibleValue"]["ecv"] >= 0
    assert len(d["reasons"]) > 0


def test_planner_produces_plan():
    scorer = build_scorer(CONFIG)
    src = pd.read_parquet(CONFIG.source_path)
    stops = build_plans(src, scorer, plan_date="2026-11-16")
    assert len(stops) > 0
    assert stops["in_plan"].sum() > 0
    # ECV is non-negative and probability is bounded
    assert (stops["ecv"] >= 0).all()
    assert stops["recovery_probability"].between(0, 1).all()


def test_geocoder_rule_and_fuzzy():
    """Rule+fuzzy text geocoder: exact match, fuzzy fallback on a typo, None on nonsense."""
    try:
        from geo.geocode import Geocoder, _HAS_FUZZ
        gc = Geocoder()
    except Exception:
        import pytest
        pytest.skip("gazetteer not available")
    # exact
    assert gc.resolve_from_text("Bhagalpur town, Bihar", "Bihar") is not None
    # nonsense -> no match
    assert gc.resolve_from_text("zzzzqqqq wwww", "Bihar") is None
    # fuzzy fallback recovers a 1-char typo (only if rapidfuzz present)
    if _HAS_FUZZ:
        res = gc.resolve_from_text("bhagalpvr xxxx", "Bihar")
        assert res is not None and res[2] == "text-fuzzy"


def test_fill_missing_coords_is_safe():
    """fill_missing_coords only fills no-location rows and never errors on mixed dtypes."""
    from geo.geocode import fill_missing_coords
    df = pd.DataFrame({
        "geo_level": ["none", "pin"],
        "best_lat": [None, "25.3"], "best_lon": [None, "85.1"],
        "geo_uncertainty_km": [None, "12"],
        "address_raw": ["Bhagalpur town", "somewhere"],
        "state": ["Bihar", "Bihar"], "district": ["Bhagalpur", "Patna"],
        "position_source": ["none", "post office directory: pin"],
    })
    out = fill_missing_coords(df)
    assert "text_geocoded" in out.columns
    # the already-located row is untouched
    assert str(out.loc[1, "geo_level"]) == "pin"


def test_predict_batch_ranks_by_priority():
    """Batch endpoint scores many customers and returns them ranked by ECV (priority)."""
    _ensure_live_run()
    client = TestClient(app)
    body = {"customers": [
        {"customer_id": "small", "inputs": {"dpd_bucket_est": "31-60", "arrears_est": 5000, "emi_total": 3000}},
        {"customer_id": "big", "inputs": {"dpd_bucket_est": "90+", "arrears_est": 95000, "emi_total": 12000}},
    ]}
    r = client.post("/ai/visit-plans/predict/batch", json=body)
    assert r.status_code == 200
    d = r.json()
    assert d["count"] == 2
    cs = d["customers"]
    # sorted by ECV descending, priorityRank 1..n
    assert cs[0]["priorityRank"] == 1 and cs[-1]["priorityRank"] == len(cs)
    ecvs = [c["expectedCollectibleValue"]["ecv"] for c in cs]
    assert ecvs == sorted(ecvs, reverse=True)
    # every customer carries the SAME full detail as the single endpoint
    for c in cs:
        assert "band" in c and "nextStep" in c and "reasons" in c
        assert "ecv" in c["expectedCollectibleValue"] and "lane" in c["expectedCollectibleValue"]
        assert "inputsReceived" in c and "contact" in c


def test_predict_echoes_all_inputs():
    """Single predict echoes every field the caller sent (scoring + operational)."""
    _ensure_live_run()
    client = TestClient(app)
    body = {"customer_id": "X", "inputs": {"customer_name": "Test User", "mobile": "999",
            "address_raw": "Some address, Bihar", "dpd_est_max": 90, "state": "Bihar"}}
    r = client.post("/ai/visit-plans/predict", json=body)
    assert r.status_code == 200
    d = r.json()
    for k in ("customer_name", "mobile", "address_raw", "dpd_est_max", "state"):
        assert k in d["inputsReceived"]
    assert d["contact"]["customerName"] == "Test User"


def test_predict_batch_routes_by_pin():
    """Batch with route=true resolves pins to coordinates and adds a geographic stopSequence."""
    _ensure_live_run()
    client = TestClient(app)
    body = {"route": True, "customers": [
        {"customer_id": "a", "inputs": {"pin": "841101", "district": "Saran", "state": "Bihar",
                                        "dpd_bucket_est": "90+", "arrears_est": 90000, "emi_total": 9000}},
        {"customer_id": "b", "inputs": {"pin": "841221", "district": "Saran", "state": "Bihar",
                                        "dpd_bucket_est": "31-60", "arrears_est": 6000, "emi_total": 3000}},
    ]}
    r = client.post("/ai/visit-plans/predict/batch", json=body)
    assert r.status_code == 200
    d = r.json()
    assert d["routing"] is not None and d["routing"]["routable"] >= 1
    seqs = [c["visitRoute"].get("stopSequence") for c in d["customers"]]
    assert any(s is not None for s in seqs)   # at least one got a route position


def test_extract_landmarks():
    """The landmark extractor pulls 'name + hint' phrases from a messy address, no LLM."""
    from geo.geocode import extract_landmarks
    lm = extract_landmarks("S/o Ram, near Hanuman Mandir, behind SBI Bank, Chapra, Bihar 841301")
    assert any("mandir" in p for p in lm)         # hanuman mandir captured
    assert any("hanuman" in p for p in lm)
    assert any("bank" in p for p in lm)
    assert extract_landmarks("no landmark here just a village name") == []


def test_landmark_geocode_safe_without_url(monkeypatch):
    """With no MODEL4_GEOCODER_URL the landmark tier is skipped and resolve still returns a
    centroid from the offline gazetteer - never crashes, never calls the network."""
    from geo.geocode import remote_landmark, remote_search
    assert remote_landmark("", "near Hanuman Mandir, Chapra") is None   # empty url -> None
    assert remote_search("", "anything") is None
    monkeypatch.delenv("MODEL4_GEOCODER_URL", raising=False)
    from geo.centroids import get_resolver
    res = get_resolver().resolve({"pin": "841301", "district": "Saran", "state": "Bihar",
                                  "address_raw": "near Hanuman Mandir, Chapra"})
    assert res is not None                      # fell through to a village/pincode centroid
    assert not str(res[2]).startswith("landmark:")   # landmark tier did NOT fire (no url)


def _two_eligible_rows():
    src = pd.read_parquet(CONFIG.source_path)
    if "visit_eligible" in src.columns:
        src = src[pd.to_numeric(src["visit_eligible"], errors="coerce").fillna(0) == 1]
    return src.head(2).reset_index(drop=True).copy()


def test_visit_outcome_hold_already_paid():
    """A customer whose last field visit found ALREADY_PAID is held out of tomorrow's route
    (verify, not re-visit); a NON_CONTACTED one is not held."""
    df = _two_eligible_rows()
    df["last_disposition"] = ["ALREADY_PAID", "NON_CONTACTED"]
    stops = build_plans(df, build_scorer(CONFIG), plan_date="2026-11-20", route=False)
    held = stops.iloc[0]
    assert "already paid" in str(held["skip_reason"]).lower() and not bool(held["in_plan"])


def test_collector_allocation_sets_territory():
    """When a collector is assigned, the territory becomes that collector (real allocation)."""
    df = _two_eligible_rows().head(1)
    df["collector_id"] = "382"
    df["collector_source"] = "last_visit"
    stops = build_plans(df, build_scorer(CONFIG), plan_date="2026-11-20", route=False)
    assert stops.iloc[0]["territory"] == "collector:382"
    assert str(stops.iloc[0]["collector_id"]).split(".")[0] == "382"


def test_pointintime_scorer_fallback_safe():
    """Point-in-time scorer: model-scores a row carrying the Model-1 feed, falls back to the
    scorecard for a row without it; every row gets a probability (none NaN)."""
    from field_visit.scorer import PointInTimeScorer
    sc = PointInTimeScorer(CONFIG.model_dir)
    df = pd.DataFrame([
        {"dpd": 40, "arrears_amount": 9000, "paid_to_due_weighted_6m": 0.3, "emi": 3000,
         "principal": 100000, "dpd_bucket": "30-60", "product_type": "x", "days_since_last_payment": 20},
        {"dpd_est_max": 95, "arrears_est": 90000},     # no Model-1 feed -> scorecard fallback
    ])
    assert bool(sc._has_pit(df).iloc[0]) and not bool(sc._has_pit(df).iloc[1])
    out = sc.score(df)
    assert out["recovery_probability"].notna().all()
    assert set(out["band"]).issubset({"High", "Medium", "Low"})
