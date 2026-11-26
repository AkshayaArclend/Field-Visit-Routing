# -*- coding: utf-8 -*-
"""Model 4 (F19) - features + the (interim) recovery label, shared by the bake-off and finalize.

THE LABEL IS A PROXY, ON PURPOSE.
The Feature-19 attributes review is explicit: there is no field-visit table and no visit
outcome anywhere in Collections yet - "visit outcome ... must be built", and the single
closest proxy for visit success available today is 'payment collected on visit'. So there is
nothing real to train a supervised model on at t0.

Rather than block, we do exactly what Model 3 did on synthetic data: we generate a
domain-grounded, noisy proxy target `recovered` (= a meaningful payment lands within ~30 days
of a visit) from the real behavioural drivers in the dataset, and we build the ENTIRE pipeline
and service around it. When the collector app starts logging real dispositions + 7-day payment
(the flywheel in the approach doc), this one function is swapped for the real label and the whole
bake-off re-runs unchanged. Everything downstream (ECV, clustering, API) is label-agnostic.

The proxy is built from several drivers with interactions and Bernoulli noise, so the model
comparison is genuine (no learner can trivially recover it, metrics stay < 1.0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "recovered"

# categoricals CatBoost / LightGBM / XGBoost handle natively; ordinal-encoded for sklearn models
CATEGORICAL = ["dpd_bucket_est", "state", "geo_level", "m1_band_worst", "loan_book"]

NUMERIC = [
    "dpd_est_max", "days_since_last_payment", "emi_total", "principal_outstanding",
    "total_outstanding", "penalty_outstanding", "arrears_est", "loans_total", "loans_active",
    "loans_npa", "promises_made", "promises_kept", "promise_kept_rate", "cibil_score",
    "bureau_total_lenders", "bureau_total_dpd", "bureau_total_arrears",
    "bureau_other_lender_outstanding", "customers_at_same_address", "m1_probability_max",
    "m1_amount_at_risk", "geo_uncertainty_km", "is_npa", "mobile_valid", "pin_valid",
    "has_other_address", "matured_with_balance", "principal_ratio", "penalty_ratio",
]

FEATURES = NUMERIC + CATEGORICAL
SEED = 42


# --------------------------------------------------------------------------- loading
def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def load_prepared(path: str) -> pd.DataFrame:
    """Load the raw field_visit_customers export and build model columns."""
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df.replace({"": np.nan, "null": np.nan, "None": np.nan, "nan": np.nan})

    for c in NUMERIC:
        if c in df.columns and c not in ("principal_ratio", "penalty_ratio"):
            df[c] = _num(df[c])

    tot = _num(df["total_outstanding"]).replace(0, np.nan)
    df["principal_ratio"] = (_num(df["principal_outstanding"]) / tot).clip(0, 1)
    df["penalty_ratio"] = (_num(df["penalty_outstanding"]) / tot).clip(0, 1)

    for c in CATEGORICAL:
        if c in df.columns:
            df[c] = df[c].astype("string").fillna("NA").astype(str)
        else:
            df[c] = "NA"

    # keep only eligible, locatable cases for modelling (same filter the planner uses)
    if "visit_eligible" in df.columns:
        df = df[_num(df["visit_eligible"]).fillna(0) == 1].copy()
    df = df.reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- proxy label
def _n01(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


def make_recovery_label(df: pd.DataFrame, seed: int = SEED, base_rate: float = 0.22):
    """Domain-grounded, noisy proxy for 'a visit recovers money'. Returns (y, p_true).

    Drivers (all real columns): payment recency (strongest), promise-keeping, how much of the
    balance is real principal vs penalty, bureau capacity (pays other lenders), CIBIL, DPD
    severity (negative), M1 worsening-probability (negative), shared-address bonus, plus a
    recency x promise interaction so non-linear learners can out-perform plain logistic.
    """
    rng = np.random.default_rng(seed)
    g = lambda c: df[c].astype(float) if c in df.columns else pd.Series(np.nan, index=df.index)

    dslp = g("days_since_last_payment")
    rec = (1.0 - _n01(dslp.fillna(540), 0, 365))             # recent payer -> high; never -> ~0
    prom_made = g("promises_made").fillna(0)
    prom = np.where(prom_made > 0, g("promise_kept_rate").fillna(0.0), 0.30)
    pr = g("principal_ratio").fillna(0.5)
    cap = np.where(g("bureau_other_lender_outstanding").fillna(0) > 0, 1.0, 0.30)
    cib = _n01(g("cibil_score"), 300, 820)
    cib = pd.Series(cib).fillna(0.40).values
    dpd_pen = _n01(g("dpd_est_max").fillna(0), 0, 180)
    sameaddr = np.where(g("customers_at_same_address").fillna(1) > 1, 1.0, 0.0)
    m1pen = g("m1_probability_max").fillna(0.0)              # P(worsen) -> lowers recovery

    z = (-1.25
         + 2.20 * rec
         + 1.10 * np.asarray(prom, float)
         + 0.80 * pr
         + 0.70 * np.asarray(cap, float)
         + 0.60 * cib
         - 1.60 * dpd_pen
         + 0.50 * np.asarray(sameaddr, float)
         - 1.00 * m1pen
         + 1.30 * rec * np.asarray(prom, float))             # interaction (non-linear signal)

    z = z + rng.normal(0, 0.80, size=len(df))                # irreducible noise -> AUC < 1

    # shift intercept so the positive rate lands near base_rate (realistic field-recovery rate)
    from scipy.special import expit
    for _ in range(40):
        p = expit(z)
        if abs(p.mean() - base_rate) < 0.005:
            break
        z = z - (p.mean() - base_rate) * 4.0
    p = expit(z)
    y = (rng.random(len(df)) < p).astype(int)
    return pd.Series(y, index=df.index, name=TARGET), pd.Series(p, index=df.index, name="p_true")


# --------------------------------------------------------------------------- splits
def get_label(df: pd.DataFrame, seed: int = SEED):
    """Use the real/simulated visit-outcome label if the frame carries one ('recovered' from the
    synthetic field-visit log, or the real field_visits join later); otherwise fall back to the
    snapshot-derived synthetic label. Returns (y, p_true_or_None, source)."""
    if TARGET in df.columns and pd.to_numeric(df[TARGET], errors="coerce").notna().any():
        return pd.to_numeric(df[TARGET], errors="coerce").fillna(0).astype(int), None, "visit_log"
    y, p_true = make_recovery_label(df, seed=seed)
    return y, p_true, "snapshot_synthetic"


def split_frames(df: pd.DataFrame, seed: int = SEED):
    """Stratified 60/20/20 train/valid/test. No usable time column exists in this snapshot,
    so the split is random-stratified (documented limitation; a temporal split replaces it
    once multiple as_of snapshots exist)."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(df))
    y = df[TARGET]
    tr, tmp = train_test_split(idx, test_size=0.40, random_state=seed, stratify=y)
    va, te = train_test_split(tmp, test_size=0.50, random_state=seed, stratify=y.iloc[tmp])
    return {"train": df.iloc[tr].reset_index(drop=True),
            "valid": df.iloc[va].reset_index(drop=True),
            "test":  df.iloc[te].reset_index(drop=True)}


def feature_columns(df: pd.DataFrame):
    return [c for c in FEATURES if c in df.columns]
