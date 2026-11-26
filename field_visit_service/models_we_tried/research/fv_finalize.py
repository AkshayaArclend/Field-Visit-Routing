# -*- coding: utf-8 -*-
"""Finalise Model 4 (F19) recovery-propensity scorer = CatBoost.

Why CatBoost and not the top-AUC row (random_forest, +0.0008 AUC): the bake-off AUCs are all
within noise of each other (ceiling 0.847), but the score is multiplied by rupees to get ECV,
so calibration and ranking quality decide the money, not a 0.0008 AUC edge. CatBoost has the
best PR-AUC (0.52 vs 0.49), the best Brier and the best logloss of any single model, handles
the categoricals natively, and keeps Model 4 consistent with Models 2 & 3. RandomForest
probabilities are famously mis-calibrated, which would distort every ECV.

Trains on train+valid, reports test metrics + calibration, and writes the finalised artefacts:
  finalised_models_v1/visit_recovery_score/{recovery_catboost_v1.cbm, meta.json}
  field_visit/typical_case.json   (median/mode case for the live-predict fill)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fv_features import (CATEGORICAL, TARGET, feature_columns, get_label, load_prepared,
                         split_frames)

VERSION = "visit-recovery-catboost-v1-2026-11-15"
SVC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))   # field_visit_service/
OUT = os.path.join(SVC, "finalised_models_v1", "visit_recovery_score")
BANDS_DOC = [("High", 0.45), ("Medium", 0.25), ("Low", 0.0)]


def main(path):
    df = load_prepared(path)
    y, _, label_source = get_label(df)
    df[TARGET] = y.values if hasattr(y, "values") else y
    feats = feature_columns(df)
    cats = [c for c in CATEGORICAL if c in feats]
    g = split_frames(df)

    def prep(fr):
        X = fr[feats].copy()
        for c in cats:
            X[c] = X[c].astype(str).fillna("NA")
        return X

    # train on train+valid (early stopping on a slice of valid), test held out
    trv = pd.concat([g["train"], g["valid"]], ignore_index=True)
    ytrv = trv[TARGET].astype(int)
    from sklearn.model_selection import train_test_split
    Xtr, Xes, ytr, yes = train_test_split(prep(trv), ytrv, test_size=0.15,
                                          random_state=42, stratify=ytrv)
    model = CatBoostClassifier(loss_function="Logloss", eval_metric="AUC", iterations=3000,
                               depth=6, l2_leaf_reg=6, learning_rate=0.05, random_seed=42,
                               od_type="Iter", od_wait=120, verbose=0)
    model.fit(Pool(Xtr, ytr, cat_features=cats),
              eval_set=Pool(Xes, yes, cat_features=cats), use_best_model=True)

    yte = g["test"][TARGET].astype(int).values
    pte = model.predict_proba(prep(g["test"]))[:, 1]
    k = max(1, len(yte) // 10); top = np.argsort(-pte)[:k]
    test_metrics = {"n": int(len(yte)), "base": round(float(yte.mean()), 4),
                    "auc": round(roc_auc_score(yte, pte), 4),
                    "pr_auc": round(average_precision_score(yte, pte), 4),
                    "brier": round(brier_score_loss(yte, pte), 4),
                    "logloss": round(log_loss(yte, pte), 4),
                    "top_decile_lift": round(float(yte[top].mean() / yte.mean()), 2),
                    "top_decile_rate": round(float(yte[top].mean()), 4)}
    print("TEST:", json.dumps(test_metrics))

    # calibration check (raw is what we ship if it's not clearly worse)
    pv = model.predict_proba(prep(g["valid"]))[:, 1]
    yv = g["valid"][TARGET].astype(int).values
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(np.log(pv / (1 - pv)).reshape(-1, 1), yv)
    iso = IsotonicRegression(out_of_bounds="clip").fit(pv, yv)
    pp = platt.predict_proba(np.log(pte / (1 - pte)).reshape(-1, 1))[:, 1]
    pi = iso.predict(pte)
    print("calibration test Brier  raw=%.4f  platt=%.4f  iso=%.4f"
          % (brier_score_loss(yte, pte), brier_score_loss(yte, pp), brier_score_loss(yte, pi)))

    # band distribution on test
    bands = np.asarray(pd.cut(pte, bins=[-1, 0.25, 0.45, 2], labels=["Low", "Medium", "High"]))
    band_rows = []
    for b in ["High", "Medium", "Low"]:
        m = bands == b
        if m.sum():
            band_rows.append({"band": b, "n": int(m.sum()),
                              "share": round(float(m.mean()), 3),
                              "actual_recovery": round(float(yte[m].mean()), 3)})
    print("bands:", band_rows)

    # feature importance
    imp = model.get_feature_importance(Pool(prep(g["test"]), yte, cat_features=cats))
    fi = sorted(zip(feats, [round(float(x), 3) for x in imp]), key=lambda t: -t[1])

    os.makedirs(OUT, exist_ok=True)
    model.save_model(os.path.join(OUT, "recovery_catboost_v1.cbm"))
    meta = {"model": "visit-recovery-catboost-v1", "version": VERSION,
            "learner": "CatBoost (depth 6, l2_leaf_reg 6, lr 0.05)",
            "target": TARGET, "label_source": label_source,
            "label_note": ("Trained on the SIMULATED field-visit log (synthetic/generate_visits.py) "
                           "which stands in for the flywheel: label = paid_after_visit within 30 days, "
                           "driven by found->met->disposition->payment. Still synthetic - retrain on "
                           "the real field_visits table once it exists (the pipeline is unchanged)."),
            "features": feats, "cat_features": cats, "n_features": len(feats),
            "best_iteration": int(model.get_best_iteration()), "calibration": "raw",
            "test_metrics": test_metrics, "bands": band_rows,
            "band_cuts": {"High": 0.45, "Medium": 0.25, "Low": 0.0},
            "feature_importance": fi,
            "bakeoff": "see models_we_tried/bakeoff_results.json",
            "as_of": "2026-11-04 (dataset snapshot)"}
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("saved model + meta to", OUT)

    # typical_case.json: median numerics + mode categoricals over eligible rows (for live fill)
    typ = {}
    for c in feats:
        if c in cats:
            typ[c] = str(df[c].mode(dropna=True).iloc[0]) if df[c].notna().any() else "NA"
        else:
            v = pd.to_numeric(df[c], errors="coerce").median()
            typ[c] = None if pd.isna(v) else (int(v) if float(v).is_integer() else round(float(v), 4))
    # a couple of amount columns the ECV needs, too
    for c in ["emi_total", "arrears_est", "total_outstanding", "principal_outstanding"]:
        v = pd.to_numeric(df[c], errors="coerce").median()
        typ[c] = None if pd.isna(v) else round(float(v), 2)
    with open(os.path.join(SVC, "field_visit", "typical_case.json"), "w", encoding="utf-8") as f:
        json.dump(typ, f, indent=2)
    print("wrote typical_case.json  | top features:", fi[:6])


if __name__ == "__main__":
    main(sys.argv[1])
