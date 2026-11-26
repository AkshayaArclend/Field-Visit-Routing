# -*- coding: utf-8 -*-
"""Visit recovery-propensity scorer (Model 4, F19).

Core model: a CatBoost classifier -> P(a visit recovers money) for a case, as a raw
(well-calibrated) probability placed into a High / Medium / Low recovery band. Chosen in the
bake-off over RandomForest/XGBoost/LightGBM/logreg on PR-AUC + calibration (see
models_we_tried/). The probability is turned into Expected Collectible Value (ECV) by the
planner; this class only scores.

NOTE: trained on an interim proxy label (no real visit outcomes exist yet - see meta.json
label_note). The class is label-agnostic: retraining on real outcomes changes nothing here.
"""
from __future__ import annotations

import json
import os
from typing import List

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

# recovery-propensity bands (on the probability); action is the collector/planner guidance
BANDS = [("High", 0.45, "Strong recovery chance - prioritise an in-person visit"),
         ("Medium", 0.25, "Worth a visit if it is on the route"),
         ("Low", 0.0, "Low recovery chance - prefer a remote channel or skip")]

# plain-word labels for the main-reason output
LABELS = {
    "dpd_est_max": "days past due (worst loan)", "dpd_bucket_est": "delinquency bucket",
    "days_since_last_payment": "days since the last payment", "emi_total": "total EMI",
    "principal_outstanding": "principal outstanding", "total_outstanding": "total outstanding",
    "penalty_outstanding": "penalty outstanding", "arrears_est": "estimated arrears",
    "principal_ratio": "share of balance that is real principal",
    "penalty_ratio": "share of balance that is penalty",
    "promises_made": "promises made", "promises_kept": "promises kept",
    "promise_kept_rate": "promise-kept rate", "cibil_score": "CIBIL score",
    "bureau_total_lenders": "lenders on bureau", "bureau_total_dpd": "bureau total DPD",
    "bureau_total_arrears": "bureau total arrears",
    "bureau_other_lender_outstanding": "outstanding with other lenders",
    "customers_at_same_address": "borrowers at the same address",
    "m1_probability_max": "F1 risk probability", "m1_amount_at_risk": "F1 amount at risk",
    "m1_band_worst": "F1 risk band", "geo_uncertainty_km": "location uncertainty (km)",
    "geo_level": "location granularity", "state": "state", "loan_book": "loan book",
    "is_npa": "is NPA", "mobile_valid": "valid mobile", "pin_valid": "valid pincode",
    "has_other_address": "has another address", "matured_with_balance": "matured with balance",
    "loans_total": "loans total", "loans_active": "loans active", "loans_npa": "loans in NPA",
}


def band_for(p: float) -> tuple:
    for name, lo, step in BANDS:
        if p >= lo:
            return name, step
    return "Low", BANDS[-1][2]


class VisitScorer:
    def __init__(self, model_dir: str, sub_dir: str = "visit_recovery_score"):
        score_dir = os.path.join(model_dir, sub_dir)
        self.meta = json.load(open(os.path.join(score_dir, "meta.json"), encoding="utf-8"))
        self.feats: List[str] = self.meta["features"]
        self.cats: List[str] = self.meta["cat_features"]
        self.version: str = self.meta["version"]
        # band cuts from meta (real-label recalibrated) if present, else the module defaults
        action = {name: act for name, _, act in BANDS}
        if self.meta.get("bands"):
            self.bands = [(n, float(lo), action.get(n, "")) for n, lo in self.meta["bands"]]
        else:
            self.bands = BANDS
        self.model = CatBoostClassifier()
        self.model.load_model(os.path.join(score_dir, "recovery_catboost_v1.cbm"))

    def _band(self, p: float) -> tuple:
        for name, lo, step in self.bands:
            if p >= lo:
                return name, step
        return self.bands[-1][0], self.bands[-1][2]

    # ---------------------------------------------------------------- derived + frame
    @staticmethod
    def add_derived(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if df.get("total_outstanding") is None:          # not a field-visit feature frame (e.g. PIT) - skip
            return df
        tot = pd.to_numeric(df["total_outstanding"], errors="coerce").replace(0, np.nan)
        if "principal_ratio" not in df.columns:
            df["principal_ratio"] = (pd.to_numeric(df.get("principal_outstanding"), errors="coerce") / tot).clip(0, 1)
        if "penalty_ratio" not in df.columns:
            df["penalty_ratio"] = (pd.to_numeric(df.get("penalty_outstanding"), errors="coerce") / tot).clip(0, 1)
        return df

    def _frame(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self.add_derived(df)
        X = pd.DataFrame(index=df.index)
        for f in self.feats:
            if f in self.cats:
                X[f] = df[f].astype(str).fillna("NA") if f in df.columns else "NA"
            else:
                X[f] = pd.to_numeric(df[f], errors="coerce") if f in df.columns else np.nan
        return X

    # ---------------------------------------------------------------- scoring
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._frame(df))[:, 1]

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.predict(df)
        out = pd.DataFrame(index=df.index)
        out["recovery_probability"] = p
        bands = [self._band(float(x)) for x in p]
        out["band"] = [b[0] for b in bands]
        out["next_step"] = [b[1] for b in bands]
        out["model_version"] = self.version
        return out

    def reasons(self, df: pd.DataFrame, k: int = 6):
        """Top features by SHAP contribution for the first row: reasons + signed drivers."""
        import numpy as _np
        try:
            from catboost import Pool
            X = self._frame(df.iloc[[0]])
            pool = Pool(X, cat_features=self.cats)
            shap = self.model.get_feature_importance(pool, type="ShapValues")[0]
            contrib = shap[:-1]
        except Exception:
            return [], []
        def _py(v):
            if hasattr(v, "item"):          # numpy scalar -> native python
                v = v.item()
            if isinstance(v, float) and _np.isnan(v):
                return None
            return v

        order = _np.argsort(-_np.abs(contrib))[:k]
        reasons, drivers = [], []
        for i in order:
            f = self.feats[i]; c = float(contrib[i]); val = _py(df.iloc[0].get(f))
            label = LABELS.get(f, f)
            reasons.append({"text": "%s: %s" % (label, val), "feature": f, "label": label,
                            "value": val, "shap": round(c, 4),
                            "effect": "raises recovery chance" if c > 0 else "lowers recovery chance"})
            drivers.append({"feature": f, "label": label, "value": val, "shap": round(c, 4),
                            "points": "towards recovery" if c > 0 else "against recovery"})
        return reasons, drivers


class PointInTimeScorer:
    """Serves the point-in-time recovery model (Model-1 features as-of today, CV AUC 0.854 - the
    strongest Model-4 scorer). A customer carrying the Model-1 feature feed is scored by the model;
    one without it (no bridge to a core loan id) falls back to the transparent scorecard, so every
    customer still gets a score. The probability drives ECV either way."""

    PROBE = ("dpd", "arrears_amount", "paid_to_due_weighted_6m")   # PIT-only cols -> present == bridged

    def __init__(self, model_dir: str):
        self.pit = VisitScorer(model_dir, sub_dir="visit_recovery_pointintime")
        from .scorecard import ScorecardScorer
        self.fallback = ScorecardScorer(model_dir)
        self.version = self.pit.version + "+scorecard-fallback"
        self.feats = self.pit.feats
        self.cats = self.pit.cats
        self.meta = self.pit.meta
        self.bands = self.pit.bands        # explain.py reads scorer.bands for the band ladder

    def _has_pit(self, df: pd.DataFrame) -> pd.Series:
        probe = [c for c in self.PROBE if c in df.columns]
        if not probe:
            return pd.Series(False, index=df.index)
        present = pd.concat([pd.to_numeric(df[c], errors="coerce") for c in probe], axis=1)
        return present.notna().any(axis=1)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Probability per row: the PIT model where the Model-1 feed is present, the scorecard
        elsewhere. (explain.py calls scorer.predict(df)[0] for the single /predict response.)"""
        mask = self._has_pit(df)
        p = np.full(len(df), np.nan, dtype=float)
        if mask.any():
            p[mask.values] = self.pit.predict(df[mask])
        if (~mask).any():
            p[(~mask).values] = np.asarray(self.fallback.predict(df[~mask]), dtype=float)
        return p

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        mask = self._has_pit(df)
        out = pd.DataFrame(index=df.index)
        out["recovery_probability"] = np.nan
        out["band"] = None
        out["next_step"] = None
        cols = ["recovery_probability", "band", "next_step"]
        if mask.any():
            s = self.pit.score(df[mask])
            out.loc[mask, cols] = s[cols].values
        if (~mask).any():
            s = self.fallback.score(df[~mask])
            out.loc[~mask, cols] = s[cols].values
        out["model_version"] = self.version
        return out

    def reasons(self, df: pd.DataFrame, k: int = 6):
        if len(df) and bool(self._has_pit(df.iloc[[0]]).iloc[0]):
            return self.pit.reasons(df, k)
        r = getattr(self.fallback, "reasons", None)
        return r(df, k) if r else ([], [])


def build_scorer(cfg):
    """Pick the live scorer. Default = the honest rule-based scorecard (no deps, validated AUC 0.70);
    'catboost' = the field-visit-feature challenger; 'pointintime' = the strongest model (Model-1
    features as-of today, AUC 0.854, with a scorecard fallback). Set MODEL4_SCORER to switch."""
    kind = getattr(cfg, "scorer_kind", "scorecard")
    if kind == "pointintime":
        return PointInTimeScorer(cfg.model_dir)
    if kind == "catboost":
        return VisitScorer(cfg.model_dir)
    from .scorecard import ScorecardScorer
    return ScorecardScorer(cfg.model_dir)
