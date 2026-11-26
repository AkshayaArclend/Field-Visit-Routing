# -*- coding: utf-8 -*-
"""Point-in-time Model 4 training set + model (the leakage-free rebuild).

Joins each real field visit to the customer's state AS-OF the visit date, using Model 1's
time-series snapshots (1.02M rows, ~146 snapshots/loan). This removes the temporal leakage of the
single-snapshot model: every feature is the loan's state the model could have known the day of the
visit, never after.

Chain:  visit (loan_account_number 'VL…', created_at)  ->  core loan_id (Phase-1_2 loan_accounts)
        ->  Model1 snapshot with snapshot_date <= visit_date (merge_asof)  ->  point-in-time features
Label:  ALREADY_PAID = recovered (1); clear-negatives = 0; ambiguous excluded.

Outputs training_data/field_visit_pointintime.parquet and reports 5-fold CV vs the snapshot model.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SVC = os.path.dirname(HERE)
COLL = os.path.dirname(os.path.dirname(SVC))   # ...\Collections
M1_SNAP = os.path.join(COLL, "A_M1_No credit", "model1_training_snapshots.parquet")
PHASE = r"C:\Users\Akshaya\Downloads\Phase-1_2(in).csv"
TAGS_SQL = (r"C:\Users\Akshaya\Downloads"
            r"\_SELECT_ld_loan_account_number_cu_customer_code_ct_id_ct_loan_id_202611171301.sql")
VL2ID_CACHE = os.path.join(HERE, "vl_to_coreid.parquet")
OUT = os.path.join(SVC, "training_data", "field_visit_pointintime.parquet")

POS = {"ALREADY_PAID"}
NEG = {"NON_CONTACTED", "NON_CONTACTABLE", "EMI_UNPAID", "REFUSE_TO_PAY", "WRONG_NUMBER", "CONTACTED"}
# Model-1 snapshot columns to use as features (behavioural/dpd/payment state; NO label_* = future)
# dropped: ids/dates, text, AND calendar fields (month_of_year encodes the Aug bulk-sweep =
# campaign artifact, not a recovery signal — same calendar-leak we removed in Model 2).
DROP_COLS = {"loan_id", "snapshot_date", "snapshot_day", "schedule_note", "before_reschedule",
             "product_name", "preferred_language", "disbursement_month", "model_segment",
             "month_of_year", "day_of_month"}
# also drop any Model-1 forward-looking target columns (label_* and y_*) = direct leakage
CAT = ["product_type", "dpd_bucket"]


def norm(t):
    return re.sub(r"[\s\-]+", "_", str(t).strip().upper())


def vl_to_coreid():
    if os.path.exists(VL2ID_CACHE):
        m = pd.read_parquet(VL2ID_CACHE)
        return dict(zip(m["vl"], m["core_id"]))
    d = {}
    for x in pd.read_csv(PHASE, usecols=["loan_accounts"])["loan_accounts"].dropna():
        try:
            arr = json.loads(x)
        except Exception:
            continue
        for lo in (arr if isinstance(arr, list) else [arr]):
            if isinstance(lo, dict) and lo.get("account_no") and lo.get("id"):
                d[str(lo["account_no"])] = str(lo["id"])
    pd.DataFrame({"vl": list(d), "core_id": list(d.values())}).to_parquet(VL2ID_CACHE, index=False)
    return d


def parse_visits():
    txt = open(TAGS_SQL, encoding="utf-8", errors="replace").read()
    rows = re.findall(r"\('(VL\d+)','CN\d+',\d+,\d+,'([^']*)',", txt)
    # created_at is the last-but-one timestamp per row; grab per-row
    recs = []
    for m in re.finditer(r"\('(VL\d+)','CN\d+',\d+,\d+,'([^']*)',.*?'(2026-\d\d-\d\d)[^']*','2026-\d\d-\d\d",
                         txt):
        recs.append((m.group(1), norm(m.group(2)), m.group(3)))
    v = pd.DataFrame(recs, columns=["vl", "tag", "visit_date"])
    v["visit_date"] = pd.to_datetime(v["visit_date"])
    v["label"] = v["tag"].map(lambda t: 1 if t in POS else (0 if t in NEG else np.nan))
    return v


def build():
    v = parse_visits()
    v2 = vl_to_coreid()
    v["loan_id"] = v["vl"].map(v2)
    v = v.dropna(subset=["loan_id", "label"]).copy()
    v["label"] = v["label"].astype(int)
    print("visits with label+core_id:", len(v), "| unique loans:", v["loan_id"].nunique())

    snap = pd.read_parquet(M1_SNAP)
    snap["snapshot_date"] = pd.to_datetime(snap["snapshot_date"])
    # exclude ids/dates/text/calendar, Model-1 modelling artifacts (split marker), and every
    # forward-looking target or label-presence flag (label_*, y_*, has_*_label, anything "label").
    feat_cols = [c for c in snap.columns if c not in DROP_COLS and c != "split"
                 and not c.startswith("label_") and not c.startswith("y_")
                 and "label" not in c]
    snap = snap[["loan_id", "snapshot_date"] + feat_cols].copy()

    # as-of join: latest snapshot on/before the visit date, per loan
    v["visit_date"] = v["visit_date"].astype("datetime64[ns]")
    snap["snapshot_date"] = snap["snapshot_date"].astype("datetime64[ns]")
    v = v.sort_values("visit_date")
    snap = snap.sort_values("snapshot_date")
    m = pd.merge_asof(v, snap, by="loan_id", left_on="visit_date", right_on="snapshot_date",
                      direction="backward")
    m = m.dropna(subset=["snapshot_date"]).reset_index(drop=True)
    gap = (m["visit_date"] - m["snapshot_date"]).dt.days
    print("joined to a point-in-time snapshot:", len(m),
          "| median as-of gap %.0f days (snapshot before visit)" % gap.median())

    feats = [c for c in feat_cols]
    # categoricals = any non-numeric snapshot column (auto-detected, robust)
    cats = [c for c in feats if not pd.api.types.is_numeric_dtype(m[c])]
    keep = ["loan_id", "visit_date", "label"] + feats
    m[keep].to_parquet(OUT, index=False)
    base = float(m["label"].mean())
    print("rows %d | recovered %d (%.1f%%) | features %d (point-in-time, leakage-free)"
          % (len(m), int(m["label"].sum()), 100 * base, len(feats)))

    # ---- 5-fold CV ----
    from catboost import CatBoostClassifier, Pool
    from sklearn.model_selection import StratifiedKFold, GroupKFold
    from sklearn.metrics import roc_auc_score, average_precision_score
    X = m[feats].copy()
    for c in cats:
        X[c] = X[c].astype(str).fillna("NA")
    y = m["label"].astype(int).values
    groups = m["loan_id"].values
    oof = np.zeros(len(m))
    gkf = GroupKFold(n_splits=5)                      # group by loan so repeat-visits don't leak across folds
    for tr, te in gkf.split(X, y, groups):
        clf = CatBoostClassifier(iterations=400, depth=4, learning_rate=0.05, l2_leaf_reg=6,
                                 random_seed=42, verbose=0)
        clf.fit(Pool(X.iloc[tr], y[tr], cat_features=cats))
        oof[te] = clf.predict_proba(Pool(X.iloc[te], cat_features=cats))[:, 1]
    auc = roc_auc_score(y, oof); ap = average_precision_score(y, oof)
    d = pd.DataFrame({"y": y, "p": oof}).sort_values("p", ascending=False)
    lift = d.iloc[:max(1, len(d)//10)]["y"].mean() / base
    print("\n=== POINT-IN-TIME model (GroupKFold by loan, leakage-free) ===")
    print("  CV AUC %.3f | PR-AUC %.3f | top-decile lift %.2fx" % (auc, ap, lift))
    print("  (vs single-snapshot leakage-safe 0.768; full-but-leaky 0.837)")
    return m


if __name__ == "__main__":
    build()
