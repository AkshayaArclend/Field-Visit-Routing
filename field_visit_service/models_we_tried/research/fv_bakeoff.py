# -*- coding: utf-8 -*-
"""Model 4 (F19) recovery-propensity BAKE-OFF.

Do not ship the first learner that works. We train several on the same splits and the same
proxy label, and pick the best by test AUC (tie-break Brier). Learners:
  - logreg        : L2 logistic regression on scaled numerics + one-hot cats (scorecard baseline)
  - random_forest : sklearn RandomForest (ordinal-encoded cats)
  - hist_gbm      : sklearn HistGradientBoosting (native categorical)
  - lightgbm      : LightGBM (native categorical)
  - xgboost       : XGBoost (enable_categorical)
  - catboost      : CatBoost (native categorical)
  - ensemble      : mean of the two strongest boosters

Usage: python -I fv_bakeoff.py <path-to-field_visit_customers.parquet>
Writes bakeoff_results.json next to this file.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fv_features import (CATEGORICAL, TARGET, feature_columns, get_label, load_prepared,
                         split_frames)

HERE = os.path.dirname(os.path.abspath(__file__))


def metrics(name, y, p):
    y = np.asarray(y); p = np.asarray(p)
    k = max(1, len(y) // 10)
    top = np.argsort(-p)[:k]
    lift = (y[top].mean() / y.mean()) if y.mean() > 0 else float("nan")
    return dict(model=name, auc=round(roc_auc_score(y, p), 4),
                pr_auc=round(average_precision_score(y, p), 4),
                brier=round(brier_score_loss(y, p), 4),
                logloss=round(log_loss(y, p), 4),
                top_decile_lift=round(float(lift), 2),
                top_decile_rate=round(float(y[top].mean()), 4))


def main(path):
    df = load_prepared(path)
    y, p_true, label_source = get_label(df)
    df[TARGET] = y.values if hasattr(y, "values") else y
    feats = feature_columns(df)
    cats = [c for c in CATEGORICAL if c in feats]
    nums = [c for c in feats if c not in cats]
    g = split_frames(df)
    Y = {k: g[k][TARGET].astype(int).values for k in g}
    ceiling = round(float(roc_auc_score(y, p_true)), 3) if p_true is not None else None
    print("label source=%s  rows=%d  features=%d (cat=%d)  base_rate=%.3f  noise_ceiling=%s"
          % (label_source, len(df), len(feats), len(cats), float(np.mean(y)), ceiling))
    print("split sizes:", {k: len(g[k]) for k in g})

    results = []
    preds_test = {}

    # ---------- sklearn: logreg + random_forest + hist_gbm ----------
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    def Xy(split):  # raw frame for a split
        return g[split][feats].copy(), Y[split]

    # logreg: scale numerics, one-hot cats
    pre_lr = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), nums),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]), cats)])
    lr = Pipeline([("pre", pre_lr), ("clf", LogisticRegression(max_iter=2000, C=1.0))])
    t0 = time.time(); lr.fit(*Xy("train"))
    preds_test["logreg"] = lr.predict_proba(g["test"][feats])[:, 1]
    results.append(metrics("logreg", Y["test"], preds_test["logreg"]))
    print("logreg (%.0fs)" % (time.time() - t0))

    # random forest: ordinal-encode cats
    pre_tree = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), nums),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), cats)])
    rf = Pipeline([("pre", pre_tree),
                   ("clf", RandomForestClassifier(n_estimators=400, max_depth=None,
                                                  min_samples_leaf=20, n_jobs=-1, random_state=42))])
    t0 = time.time(); rf.fit(*Xy("train"))
    preds_test["random_forest"] = rf.predict_proba(g["test"][feats])[:, 1]
    results.append(metrics("random_forest", Y["test"], preds_test["random_forest"]))
    print("random_forest (%.0fs)" % (time.time() - t0))

    # hist gbm: native categorical support via a small ordinal map (categories as ints)
    cat_idx = [feats.index(c) for c in cats]
    pre_hgb = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), nums),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), cats)],
        remainder="drop")
    # after this transform, columns are [nums..., cats...]; categorical mask:
    cat_mask = [False] * len(nums) + [True] * len(cats)
    hgb = Pipeline([("pre", pre_hgb),
                    ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=600,
                             max_depth=None, l2_regularization=1.0,
                             categorical_features=cat_mask, early_stopping=True,
                             validation_fraction=0.15, random_state=42))])
    t0 = time.time(); hgb.fit(*Xy("train"))
    preds_test["hist_gbm"] = hgb.predict_proba(g["test"][feats])[:, 1]
    results.append(metrics("hist_gbm", Y["test"], preds_test["hist_gbm"]))
    print("hist_gbm (%.0fs)" % (time.time() - t0))

    # ---------- LightGBM ----------
    import lightgbm as lgb
    def lgb_prep(fr):
        X = fr[feats].copy()
        for c in cats:
            X[c] = X[c].astype("category")
        return X
    lgm = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=48,
                             min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                             reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1)
    t0 = time.time()
    lgm.fit(lgb_prep(g["train"]), Y["train"],
            eval_set=[(lgb_prep(g["valid"]), Y["valid"])],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
            categorical_feature=cats)
    preds_test["lightgbm"] = lgm.predict_proba(lgb_prep(g["test"]))[:, 1]
    results.append(metrics("lightgbm", Y["test"], preds_test["lightgbm"]))
    print("lightgbm best_iter=%s (%.0fs)" % (lgm.best_iteration_, time.time() - t0))

    # ---------- XGBoost ----------
    import xgboost as xgb
    def xgb_prep(fr):
        X = fr[feats].copy()
        for c in cats:
            X[c] = X[c].astype("category")
        return X
    xgm = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=6, subsample=0.8,
                            colsample_bytree=0.8, reg_lambda=5.0, min_child_weight=5,
                            tree_method="hist", enable_categorical=True, eval_metric="auc",
                            early_stopping_rounds=100, random_state=42)
    t0 = time.time()
    xgm.fit(xgb_prep(g["train"]), Y["train"],
            eval_set=[(xgb_prep(g["valid"]), Y["valid"])], verbose=False)
    preds_test["xgboost"] = xgm.predict_proba(xgb_prep(g["test"]))[:, 1]
    results.append(metrics("xgboost", Y["test"], preds_test["xgboost"]))
    print("xgboost best_iter=%s (%.0fs)" % (xgm.best_iteration, time.time() - t0))

    # ---------- CatBoost ----------
    from catboost import CatBoostClassifier, Pool
    def cb_prep(fr):
        X = fr[feats].copy()
        for c in cats:
            X[c] = X[c].astype(str).fillna("NA")
        return X
    cb_tr = Pool(cb_prep(g["train"]), Y["train"], cat_features=cats)
    cb_va = Pool(cb_prep(g["valid"]), Y["valid"], cat_features=cats)
    cbm = CatBoostClassifier(loss_function="Logloss", eval_metric="AUC", iterations=3000,
                             depth=6, l2_leaf_reg=6, learning_rate=0.05, random_seed=42,
                             od_type="Iter", od_wait=100, verbose=0)
    t0 = time.time(); cbm.fit(cb_tr, eval_set=cb_va, use_best_model=True)
    preds_test["catboost"] = cbm.predict_proba(cb_prep(g["test"]))[:, 1]
    results.append(metrics("catboost", Y["test"], preds_test["catboost"]))
    print("catboost best_iter=%d (%.0fs)" % (cbm.get_best_iteration(), time.time() - t0))

    # ---------- ensemble of the two strongest boosters ----------
    ranked = sorted(results, key=lambda r: -r["auc"])
    top2 = [r["model"] for r in ranked if r["model"] in ("lightgbm", "xgboost", "catboost")][:2]
    if len(top2) == 2:
        p = 0.5 * preds_test[top2[0]] + 0.5 * preds_test[top2[1]]
        results.append(metrics("ensemble_%s+%s" % (top2[0], top2[1]), Y["test"], p))

    R = pd.DataFrame(results).sort_values("auc", ascending=False).reset_index(drop=True)
    print("\n================= BAKE-OFF (test split) =================")
    print(R.to_string(index=False))
    best = R.iloc[0]
    print("\nWINNER: %s  (AUC %.4f, Brier %.4f, top-decile lift %.2f)"
          % (best["model"], best["auc"], best["brier"], best["top_decile_lift"]))

    out = {"label_source": label_source, "rows_eligible": int(len(df)),
           "base_rate": round(float(np.mean(y)), 4), "noise_ceiling_auc": ceiling,
           "n_features": len(feats), "features": feats, "categorical": cats,
           "split_sizes": {k: int(len(g[k])) for k in g},
           "results": results, "winner": best["model"]}
    with open(os.path.join(HERE, "bakeoff_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote", os.path.join(HERE, "bakeoff_results.json"))


if __name__ == "__main__":
    main(sys.argv[1])
