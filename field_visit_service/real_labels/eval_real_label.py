# -*- coding: utf-8 -*-
"""First REAL-label evaluation of Model 4 scoring, using the bridged tag export.

Input: the team's `_SELECT_ld_loan_account_number_...sql` dump — customer_tags already joined to
loan_account_number (the bridge). We:
  1. parse it -> (loan_account_number, main_tag)
  2. map loan_account_number -> our customer_id (via field_visit_customers.account_nos)
  3. build a customer-level recovery label (any ALREADY_PAID = recovered)
  4. measure, honestly:
       - how good our LIVE scorecard is on the real label (AUC / lift)
       - a CatBoost trained on the real label (5-fold CV), full features AND a leakage-safe subset
  5. flag the temporal caveat loudly.

TEMPORAL CAVEAT: our features are a single Nov snapshot, not as-of each visit date (Jul-Nov).
Post-payment features (arrears, dpd, days_since_payment) may already reflect the outcome -> the
full-feature AUC is OPTIMISTIC. The leakage-safe subset drops those; trust it more.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SVC = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SVC, "models_we_tried", "research"))
from fv_features import CATEGORICAL, NUMERIC, load_prepared  # noqa: E402

FEATURES = os.path.join(SVC, "training_data", "field_visit_customers.parquet")
DEFAULT_SQL = (r"C:\Users\Akshaya\Downloads"
               r"\_SELECT_ld_loan_account_number_cu_customer_code_ct_id_ct_loan_id_202611171301.sql")

POS = {"ALREADY_PAID"}
NEG = {"NON_CONTACTED", "NON_CONTACTABLE", "EMI_UNPAID", "REFUSE_TO_PAY", "WRONG_NUMBER", "CONTACTED"}
# features that can change AFTER a payment -> drop for the leakage-safe model
POST_OUTCOME = {"arrears_est", "total_outstanding", "penalty_outstanding", "principal_outstanding",
                "days_since_last_payment", "dpd_est_max", "dpd_bucket_est", "is_npa",
                "matured_with_balance", "principal_ratio", "penalty_ratio", "payments_90d",
                "m1_amount_at_risk", "m1_probability_max", "m1_band_worst"}


def norm(t):
    return re.sub(r"[\s\-]+", "_", str(t).strip().upper())


def parse_tags(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    rows = re.findall(r"\('(VL\d+)','CN\d+',\d+,\d+,'([^']*)'", txt)
    df = pd.DataFrame(rows, columns=["loan_account_number", "main_tag"])
    df["tag"] = df["main_tag"].map(norm)
    return df


def customer_label(tags, features):
    vl = re.compile(r"VL\d{6,}")
    vl2c = {}
    for _, r in features.iterrows():
        for t in vl.findall(str(r.get("account_nos"))):
            vl2c[t] = str(r["customer_id"])
    tags["customer_id"] = tags["loan_account_number"].map(vl2c)
    t = tags.dropna(subset=["customer_id"])
    out = {}
    for cid, g in t.groupby("customer_id"):
        tset = set(g["tag"])
        if tset & POS:
            out[cid] = 1
        elif tset & NEG:
            out[cid] = 0
        # else: only ambiguous -> excluded
    return pd.Series(out, name="recovered")


def cv_auc(df, feats, cats, label="recovered", folds=5):
    from catboost import CatBoostClassifier, Pool
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score, average_precision_score
    X = df[feats].copy()
    for c in cats:
        X[c] = X[c].astype(str).fillna("NA")
    y = df[label].astype(int).values
    oof = np.zeros(len(df))
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    for tr, te in skf.split(X, y):
        m = CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=6,
                               random_seed=42, verbose=0)
        m.fit(Pool(X.iloc[tr], y[tr], cat_features=cats))
        oof[te] = m.predict_proba(Pool(X.iloc[te], cat_features=cats))[:, 1]
    return roc_auc_score(y, oof), average_precision_score(y, oof), oof


def decile_lift(y, score, base):
    d = pd.DataFrame({"y": y, "s": score}).sort_values("s", ascending=False).reset_index(drop=True)
    top = d.iloc[:max(1, len(d) // 10)]
    return (top["y"].mean() / base) if base else 0.0


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SQL
    feat_raw = pd.read_parquet(FEATURES)
    feat_raw["customer_id"] = feat_raw["customer_id"].astype(str)
    tags = parse_tags(path)
    lab = customer_label(tags, feat_raw)
    print("=== REAL-LABEL EVAL (Model 4 scoring) ===")
    print("tag rows: %d | unique tag accounts: %d" % (len(tags), tags["loan_account_number"].nunique()))
    print("customers matched to our book: %d" % len(lab))

    df = load_prepared(FEATURES)
    df["customer_id"] = df["customer_id"].astype(str)
    df = df.merge(lab.rename("recovered"), left_on="customer_id", right_index=True, how="inner")
    df = df[df["recovered"].notna()].reset_index(drop=True)
    base = float(df["recovered"].mean())
    print("trainable customers: %d | recovered %d / not %d (base rate %.1f%%)"
          % (len(df), int(df["recovered"].sum()), int((df["recovered"] == 0).sum()), 100 * base))

    feats_all = [c for c in NUMERIC + CATEGORICAL if c in df.columns]
    cats_all = [c for c in CATEGORICAL if c in feats_all]
    feats_safe = [c for c in feats_all if c not in POST_OUTCOME]
    cats_safe = [c for c in cats_all if c not in POST_OUTCOME]

    # live scorecard on the real label
    try:
        sys.path.insert(0, SVC)
        from field_visit.scorecard import ScorecardScorer
        sc = ScorecardScorer()
        p = sc.predict(df)
        p = np.asarray(p["recovery_propensity"] if isinstance(p, pd.DataFrame) else p, dtype=float)
        from sklearn.metrics import roc_auc_score, average_precision_score
        print("\n-- LIVE SCORECARD vs real label --")
        print("  AUC %.3f | PR-AUC %.3f | top-decile lift %.2fx"
              % (roc_auc_score(df["recovered"], p), average_precision_score(df["recovered"], p),
                 decile_lift(df["recovered"].values, p, base)))
    except Exception as e:
        print("  (scorecard eval skipped: %s)" % e)

    auc_f, ap_f, oof_f = cv_auc(df, feats_all, cats_all)
    auc_s, ap_s, oof_s = cv_auc(df, feats_safe, cats_safe)
    print("\n-- CatBoost on REAL label (5-fold CV) --")
    print("  FULL features     : AUC %.3f | PR-AUC %.3f | top-decile lift %.2fx   (OPTIMISTIC: temporal leakage)"
          % (auc_f, ap_f, decile_lift(df["recovered"].values, oof_f, base)))
    print("  LEAKAGE-SAFE feats : AUC %.3f | PR-AUC %.3f | top-decile lift %.2fx   (trust this one)"
          % (auc_s, ap_s, decile_lift(df["recovered"].values, oof_s, base)))
    print("    (dropped post-outcome feats: %s)" % ", ".join(sorted(POST_OUTCOME & set(feats_all))))
    print("\nCAVEAT: features are a single Nov snapshot, not as-of each visit date. For a clean")
    print("production model, features must be rebuilt as-of the visit date (point-in-time).")


if __name__ == "__main__":
    main()
