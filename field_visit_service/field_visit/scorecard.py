# -*- coding: utf-8 -*-
"""Transparent rule-based recovery scorecard (Model 4, F19) - the HONEST v1.

Why this is the default scorer, not the CatBoost model:
There is no real field-visit outcome in Collections yet (the Feature-19 attributes review says
so). A supervised model therefore has nothing real to learn from; training one on a synthetic
label makes it re-learn that label, which is circular. This scorecard makes NO predictive claim
it cannot back up: it is an explicit, documented weighting of the behavioural signals that
domain-sensibly indicate a visit is worth making. Every case can show exactly why it scored what
it did. When the flywheel logs real outcomes, the CatBoost challenger (field_visit.scorer) is
retrained and validated against this scorecard, and whichever wins on real data is promoted.

recovery_propensity (0-1) = weighted sum of six signal sub-scores (higher = more recoverable):
    recency       0.30   recent payer -> far more likely to pay again
    promise       0.22   keeps promises (neutral 0.30 if none made)
    balance       0.14   share of balance that is real principal (vs penalty junk)
    capacity      0.12   services other lenders -> has capacity to pay
    cibil         0.06   bureau score
    dpd_fresh     0.16   lower DPD -> fresher, more curable
It feeds the same ECV = recovery_propensity x amount_base as the model; the planner, store,
API and explain are unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VERSION = "visit-recovery-scorecard-v2-bureaufree-2026-11-26"

# band cuts are set from the eligible-population score distribution (~top 20% High, next ~30%
# Medium, rest Low) so the bands are operationally meaningful for a heuristic whose absolute
# scale is not calibrated to real recovery rates.
BANDS = [("High", 0.758, "Strong recovery signals - prioritise an in-person visit"),
         ("Medium", 0.596, "Worth a visit if it is on the route"),
         ("Low", 0.0, "Weak recovery signals - prefer a remote channel or skip")]

# signal -> (weight, plain label)
# BUREAU-FREE: the CIBIL and bureau-capacity signals were removed because that external bureau
# data is both sparse (~29% CIBIL / ~19% capacity) and unreliable - the same reason Model 1 does
# not use it. The scorecard now scores purely on our own loan/repayment behaviour (recency,
# promise-keeping, DPD freshness, principal-vs-penalty), consistent with the CatBoost and Model 1.
# The four weights are the original weights (0.30/0.22/0.16/0.14) renormalised to sum to 1.0.
WEIGHTS = {
    "recency":   (0.366, "payment recency"),
    "promise":   (0.268, "promise-keeping"),
    "dpd_fresh": (0.195, "DPD freshness"),
    "balance":   (0.171, "real principal vs penalty"),
}
SIGNAL_INPUTS = {   # which raw columns each signal reads (for transparency / completeness)
    "recency": ["days_since_last_payment"], "promise": ["promise_kept_rate", "promises_made"],
    "dpd_fresh": ["dpd_est_max"],
    "balance": ["principal_outstanding", "total_outstanding"],
}


def band_for(p: float) -> tuple:
    for name, lo, step in BANDS:
        if p >= lo:
            return name, step
    return "Low", BANDS[-1][2]


def _col(df, c):
    return pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)


def _subscores(df: pd.DataFrame) -> dict:
    """Each signal -> Series in [0,1], higher = more recoverable. All null-safe."""
    dslp = _col(df, "days_since_last_payment")
    rec = (1.0 - (dslp.clip(0, 365) / 365.0)).fillna(0.08)

    pm = _col(df, "promises_made").fillna(0)
    pkr = _col(df, "promise_kept_rate")
    promise = pkr.where(pm > 0, other=0.30).fillna(0.30)

    tot = _col(df, "total_outstanding").replace(0, np.nan)
    balance = (_col(df, "principal_outstanding") / tot).clip(0, 1).fillna(0.5)

    dpd_fresh = (1.0 - (_col(df, "dpd_est_max").clip(0, 180) / 180.0)).fillna(0.5)

    return {"recency": rec, "promise": promise, "dpd_fresh": dpd_fresh, "balance": balance}


class ScorecardScorer:
    """Same interface as VisitScorer (predict / score / reasons), but a transparent weighting."""

    def __init__(self, model_dir: str = None):
        self.version = VERSION
        self.bands = BANDS
        self.feats = sorted({c for cols in SIGNAL_INPUTS.values() for c in cols})
        self.cats = []
        self.meta = {
            "model": "visit-recovery-scorecard-v1", "version": VERSION,
            "learner": "transparent weighted scorecard (no training, no label required)",
            "weights": {k: v[0] for k, v in WEIGHTS.items()},
            "calibration": "n/a (bounded weighted sum)",
            "label_note": ("HONEST v1: a rule-based scorecard, NOT a trained model, because no real "
                           "visit outcome exists yet. Makes no predictive claim it cannot back up. "
                           "The CatBoost challenger (finalised_models_v1) is retrained on real "
                           "outcomes once the flywheel logs them."),
            "band_cuts": {b: lo for b, lo, _ in BANDS},
        }

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        subs = _subscores(df)
        p = sum(WEIGHTS[k][0] * subs[k] for k in WEIGHTS)
        return np.clip(p.values.astype(float), 0.0, 1.0)

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.predict(df)
        out = pd.DataFrame(index=df.index)
        out["recovery_probability"] = p
        bands = [band_for(float(x)) for x in p]
        out["band"] = [b[0] for b in bands]
        out["next_step"] = [b[1] for b in bands]
        out["model_version"] = self.version
        return out

    def reasons(self, df: pd.DataFrame, k: int = 6):
        """Per-signal weighted contribution for the first row - fully transparent (no SHAP needed)."""
        row = df.iloc[[0]]
        subs = _subscores(row)
        items = []
        for sig, (w, label) in WEIGHTS.items():
            sub = float(subs[sig].iloc[0])
            contrib = w * sub
            raw = {c: (None if c not in row.columns else row.iloc[0].get(c)) for c in SIGNAL_INPUTS[sig]}
            items.append({"signal": sig, "label": label, "subscore": round(sub, 3),
                          "weight": w, "contribution": round(contrib, 4), "inputs": raw})
        items.sort(key=lambda d: -d["contribution"])
        reasons = [{"text": "%s: %.0f%% (weight %.0f%%)" % (it["label"], it["subscore"] * 100, it["weight"] * 100),
                    "feature": it["signal"], "label": it["label"], "value": it["subscore"],
                    "contribution": it["contribution"],
                    "effect": "raises recovery chance" if it["subscore"] >= 0.5 else "lowers recovery chance"}
                   for it in items[:k]]
        drivers = [{"feature": it["signal"], "label": it["label"], "value": it["subscore"],
                    "contribution": it["contribution"],
                    "points": "towards recovery" if it["subscore"] >= 0.5 else "against recovery"}
                   for it in items[:k]]
        return reasons, drivers
