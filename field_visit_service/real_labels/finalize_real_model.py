# -*- coding: utf-8 -*-
"""Finalise the REAL-label recovery model (Model 4) = leakage-safe CatBoost.

Trains on the real field-visit outcomes (the bridged tag export), using the leakage-safe
feature set (drops post-payment fields that would leak the label in a single snapshot). Reports
honest 5-fold CV metrics, recalibrates bands from out-of-fold probabilities, and writes the
finalised artefacts so MODEL4_SCORER=catboost serves this real model:

    finalised_models_v1/visit_recovery_score/recovery_catboost_v1.cbm   (+ meta.json)
    (the previous synthetic model is backed up alongside, not deleted)

Run from the service root:  python -m real_labels.finalize_real_model
"""
import json
import os
import shutil
import sys
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SVC = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(SVC, "models_we_tried", "research"))
from fv_features import CATEGORICAL, NUMERIC, load_prepared   # noqa: E402
from eval_real_label import parse_tags, customer_label, POST_OUTCOME, DEFAULT_SQL  # noqa: E402

OUTDIR = os.path.join(SVC, "finalised_models_v1", "visit_recovery_score")
FEATURES = os.path.join(SVC, "training_data", "field_visit_customers.parquet")
VERSION = "visit-recovery-catboost-real-v1-%s" % date.today().isoformat()


def build_label_frame(sql_path):
    feat_raw = pd.read_parquet(FEATURES); feat_raw["customer_id"] = feat_raw["customer_id"].astype(str)
    tags = parse_tags(sql_path)
    lab = customer_label(tags, feat_raw)
    df = load_prepared(FEATURES); df["customer_id"] = df["customer_id"].astype(str)
    df = df.merge(lab.rename("recovered"), left_on="customer_id", right_index=True, how="inner")
    df = df[df["recovered"].notna()].reset_index(drop=True)
    df["recovered"] = df["recovered"].astype(int)
    return df


def main():
    sql_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SQL
    from catboost import CatBoostClassifier, Pool
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

    df = build_label_frame(sql_path)
    feats = [c for c in NUMERIC + CATEGORICAL if c in df.columns and c not in POST_OUTCOME]
    cats = [c for c in CATEGORICAL if c in feats]
    y = df["recovered"].astype(int).values
    base = float(y.mean())
    X = df[feats].copy()
    for c in cats:
        X[c] = X[c].astype(str).fillna("NA")

    # ---- honest 5-fold CV (out-of-fold probs for metrics + band cuts) ----
    oof = np.zeros(len(df))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    params = dict(iterations=400, depth=4, learning_rate=0.05, l2_leaf_reg=6, random_seed=42, verbose=0)
    for tr, te in skf.split(X, y):
        m = CatBoostClassifier(**params)
        m.fit(Pool(X.iloc[tr], y[tr], cat_features=cats))
        oof[te] = m.predict_proba(Pool(X.iloc[te], cat_features=cats))[:, 1]
    auc = roc_auc_score(y, oof); ap = average_precision_score(y, oof); brier = brier_score_loss(y, oof)
    d = pd.DataFrame({"y": y, "p": oof}).sort_values("p", ascending=False).reset_index(drop=True)
    top = d.iloc[:max(1, len(d) // 10)]
    lift = float(top["y"].mean() / base)

    # ---- bands from OOF prob distribution (High ~ top 20%, Medium ~ next 30%) ----
    hi = float(np.quantile(oof, 0.80)); md = float(np.quantile(oof, 0.50))
    def band(p): return "High" if p >= hi else ("Medium" if p >= md else "Low")
    df["_b"] = [band(p) for p in oof]
    band_rates = {b: {"n": int((df["_b"] == b).sum()),
                      "recovery_rate": round(float(df.loc[df["_b"] == b, "recovered"].mean()), 3)}
                  for b in ["High", "Medium", "Low"]}

    # ---- final model on ALL rows ----
    final = CatBoostClassifier(**params)
    final.fit(Pool(X, y, cat_features=cats))

    # ---- back up the synthetic model, then write the real one ----
    os.makedirs(OUTDIR, exist_ok=True)
    cbm = os.path.join(OUTDIR, "recovery_catboost_v1.cbm")
    meta_p = os.path.join(OUTDIR, "meta.json")
    if os.path.exists(cbm) and not os.path.exists(os.path.join(OUTDIR, "recovery_catboost_synth_v1.cbm")):
        shutil.copy(cbm, os.path.join(OUTDIR, "recovery_catboost_synth_v1.cbm"))
        if os.path.exists(meta_p):
            shutil.copy(meta_p, os.path.join(OUTDIR, "meta_synth_v1.json"))
    final.save_model(cbm)

    meta = {
        "version": VERSION,
        "features": feats, "cat_features": cats,
        "bands": [["High", round(hi, 4)], ["Medium", round(md, 4)], ["Low", 0.0]],
        "trained_on": "real field-visit outcomes (bridged customer_tags export)",
        "n_train": int(len(df)), "base_recovery_rate": round(base, 3),
        "cv_auc": round(auc, 3), "cv_pr_auc": round(ap, 3), "cv_brier": round(brier, 3),
        "cv_top_decile_lift": round(lift, 2),
        "band_recovery_rates": band_rates,
        "label_note": ("Real outcomes from field visits (ALREADY_PAID = recovered). Leakage-safe "
                       "feature set (post-payment fields dropped). Features are a single snapshot, "
                       "not point-in-time as-of the visit date; a point-in-time rebuild is the next "
                       "refinement. Trained on %d customers; NPA-skewed." % len(df)),
        "dropped_post_outcome": sorted(POST_OUTCOME & set(NUMERIC + CATEGORICAL)),
    }
    json.dump(meta, open(meta_p, "w", encoding="utf-8"), indent=2)

    print("=== REAL-LABEL MODEL FINALISED ===")
    print("version:", VERSION)
    print("n_train %d | base %.1f%% | CV AUC %.3f | PR-AUC %.3f | Brier %.3f | top-decile lift %.2fx"
          % (len(df), 100 * base, auc, ap, brier, lift))
    print("bands (prob cuts): High>=%.3f  Medium>=%.3f" % (hi, md))
    for b in ["High", "Medium", "Low"]:
        print("  %-6s n=%-4d real recovery %.1f%%" % (b, band_rates[b]["n"], 100 * band_rates[b]["recovery_rate"]))
    print("features (%d, leakage-safe):" % len(feats), feats)
    print("saved:", cbm)
    print("backup synthetic ->", os.path.join(OUTDIR, "recovery_catboost_synth_v1.cbm"))


if __name__ == "__main__":
    main()
