# -*- coding: utf-8 -*-
"""Rich, detailed live-prediction response for Model 4 (F19 field-visit recovery).

Takes a raw JSON body ({customer_id, case_id, as_of, inputs:{...}}), fills any feature the
caller omits from a typical case, runs the CatBoost recovery model, computes the two-lane
Expected Collectible Value, and returns a full breakdown: recovery-probability + score,
band + next step, the ECV and which lane/amount base produced it, SHAP reasons & drivers,
case / location context, band ladder, compared-to-typical, and a what-if section.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .planner import _lane

_HERE = os.path.dirname(os.path.abspath(__file__))
_TYPICAL = json.load(open(os.path.join(_HERE, "typical_case.json"), encoding="utf-8"))

QUESTION = "Chance a field visit to this borrower recovers a meaningful payment within ~30 days"


def _num(v):
    if v is None:
        return None
    if isinstance(v, (bool, str)):
        return v
    try:
        f = float(v)
        return None if f != f else (int(f) if f == int(f) else round(f, 4))
    except (TypeError, ValueError):
        return v


def build_rich_response(scorer, inputs: dict, customer_id=None, case_id=None, as_of=None) -> dict:
    inputs = dict(inputs or {})
    you_set = sorted(list(inputs))
    merged = dict(_TYPICAL)
    merged.update({k: v for k, v in inputs.items() if v is not None})

    df = pd.DataFrame([merged])
    p = float(scorer.predict(df)[0])
    sc = scorer.score(df).iloc[0]
    band, next_step = sc["band"], sc["next_step"]
    score = int(round(p * 1000))
    bands = scorer.bands
    SCORE_BANDS = [{"band": n, "minProbability": lo, "minScore": int(round(lo * 1000)), "nextStep": step}
                   for (n, lo, step) in bands]

    # two-lane ECV (same logic as the planner)
    bucket = str(merged.get("dpd_bucket_est", ""))
    lane = _lane(bucket)
    emi = float(merged.get("emi_total") or 0)
    arr = float(merged.get("arrears_est") or 0)
    amount_base = emi if lane == "early" else arr
    if amount_base <= 0:
        amount_base = arr if lane == "early" else emi
    ecv = round(p * amount_base, 2)

    reasons, drivers = scorer.reasons(df)

    cut = next(lo for (n, lo, s) in bands if n == band)
    band_text = ("%.1f%% recovery-chance is in the %s band (cut-off %.0f%%)"
                 % (p * 100, band, cut * 100))

    g = merged.get
    case = {
        "dpdBucket": bucket, "dpdMax": _num(g("dpd_est_max")), "isNpa": _num(g("is_npa")),
        "emiTotal": _num(g("emi_total")), "totalOutstanding": _num(g("total_outstanding")),
        "principalOutstanding": _num(g("principal_outstanding")),
        "penaltyOutstanding": _num(g("penalty_outstanding")), "arrearsEst": _num(g("arrears_est")),
        "daysSinceLastPayment": _num(g("days_since_last_payment")),
        "promisesMade": _num(g("promises_made")), "promiseKeptRate": _num(g("promise_kept_rate")),
        "cibilScore": _num(g("cibil_score")),
        "otherLenderOutstanding": _num(g("bureau_other_lender_outstanding")),
    }
    # who to visit / how to reach them - operational fields the collector needs (not scored)
    contact = {
        "customerName": g("customer_name"),
        "mobile": g("mobile"),
        "address": g("address_raw") or g("address") or g("address_free_text"),
        "note": "contact + address are operational (for the collector); they do not affect the score.",
    }
    # coordinate: use a provided point; otherwise RESOLVE one from pin/village/landmark (the same
    # resolver the batch route + nightly use) so a single prediction also carries a location.
    bl, bo = _num(g("best_lat")), _num(g("best_lon"))
    unc = _num(g("geo_uncertainty_km"))
    coord_source = "provided" if (bl is not None and bo is not None) else None
    if bl is None or bo is None:
        try:
            from geo.centroids import get_resolver
            res = get_resolver().resolve({
                "best_lat": None, "best_lon": None, "pin": g("pin"),
                "district": g("district"), "state": g("state"),
                "address_raw": g("address_raw") or g("address")})
            if res:
                bl, bo, coord_source = res[0], res[1], res[2]
                if unc is None:   # imply an uncertainty from how precisely we placed it
                    unc = (1.5 if str(coord_source).startswith("landmark")
                           else 5.0 if str(coord_source).startswith("village")
                           else 12.0 if coord_source == "pin-centroid" else 40.0)
        except Exception:
            pass
    routable = bl is not None and bo is not None
    location = {
        "state": g("state"), "district": g("district"), "pin": g("pin"),
        "postOffice": g("post_office"), "geoLevel": g("geo_level"),
        "geoUncertaintyKm": unc,
        "bestLat": bl, "bestLon": bo, "coordSource": coord_source,
        "borrowersAtSameAddress": _num(g("customers_at_same_address")),
        "routable": routable,
        # confidence-aware routing: can the collector trust a door-level sequence here, or should
        # they navigate to the locality and confirm the door? (the position's uncertainty decides)
        "sequenceTrust": ("door-level" if (unc or 99) <= 8.0
                          else "locality-level (confirm door on arrival)"),
    }

    compare_keys = ["days_since_last_payment", "promise_kept_rate", "dpd_est_max",
                    "principal_ratio", "cibil_score", "arrears_est"]
    compared = {f: {"you": _num(merged.get(f)), "typical": _num(_TYPICAL.get(f))}
                for f in compare_keys if f in _TYPICAL}

    # echo EVERY field the caller sent (scoring + operational), so the team sees all inputs captured
    inputs_received = {k: _num(v) for k, v in inputs.items()}
    supplied = len([k for k in inputs if k in scorer.feats])
    completeness = {"featuresSupplied": supplied,
                    "featuresFilledFromTypical": len(scorer.feats) - supplied,
                    "featuresTotal": len(scorer.feats),
                    "pctSupplied": round(100.0 * supplied / len(scorer.feats), 1),
                    "extraFieldsGiven": [k for k in inputs if k not in scorer.feats]}

    summary = ("%s: %.1f%% recovery chance -> %s band. Lane %s, expected recovery Rs %s. Action: %s."
               % (case_id or customer_id or "This case", p * 100, band, lane, f"{ecv:,.0f}", next_step))

    return {
        "customerId": customer_id, "caseId": case_id, "asOf": as_of,
        "summary": summary,
        "recoveryProbability": round(p, 4), "score": score, "scoreOutOf1000": score,
        "band": band, "nextStep": next_step, "question": QUESTION,
        "expectedCollectibleValue": {"lane": lane, "amountBase": round(amount_base, 2),
                                     "amountBaseField": "emi_total" if lane == "early" else "arrears_est",
                                     "ecv": ecv,
                                     "note": ("ECV = recovery_probability x amount_base; early lane "
                                              "uses EMI (cure value), NPA lane uses arrears.")},
        "reasons": reasons, "riskDrivers": drivers,
        "bandRule": {"band": band, "cutOff": cut, "text": band_text},
        "scoreBands": SCORE_BANDS,
        "inputsReceived": inputs_received,
        "contact": contact, "case": case, "location": location, "comparedToTypical": compared,
        "model": {"name": scorer.version, "kind": "catboost", "status": "shadow",
                  "featuresUsed": len(scorer.feats),
                  "labelNote": scorer.meta.get("label_note")},
        "inputCompleteness": completeness,
        "holdout": False, "visible": False, "runId": None, "scoredAt": None,
        "whatIf": {"filledFrom": "typical eligible case",
                   "youSet": you_set,
                   "inputsUsed": {k: _num(v) if k not in scorer.cats else v
                                  for k, v in merged.items() if k in scorer.feats
                                  or k in ("emi_total", "arrears_est", "total_outstanding")},
                   "warnings": _warnings(merged), "stored": False},
    }


def _warnings(merged):
    w = []
    pk, pm = merged.get("promises_kept"), merged.get("promises_made")
    try:
        if pk is not None and pm is not None and float(pk) > float(pm):
            w.append("promises_kept (%s) exceeds promises_made (%s)" % (_num(pk), _num(pm)))
    except (TypeError, ValueError):
        pass
    if str(merged.get("geo_level")) == "none":
        w.append("geo_level is 'none' - not routable; this case is call-only until an address resolves")
    return w
