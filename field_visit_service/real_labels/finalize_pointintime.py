# -*- coding: utf-8 -*-
"""Finalise the POINT-IN-TIME recovery model (Model 4) — the leakage-free best model.

Loads the point-in-time training set (built by build_pointintime.py: each visit joined to the
customer's Model-1 snapshot AS-OF the visit date), trains the final CatBoost, and saves the
artefact + model card. Leakage-controlled: forward-looking / split / calendar columns were already
excluded upstream; here we just confirm metrics and persist.

Serving note: this model scores on MODEL 1's snapshot features (payment behaviour / delinquency
state). To serve it live, feed a customer's CURRENT Model-1 snapshot (Model 1 already produces
these daily). The field_visit_customers-based scorers (scorecard, snapshot-catboost) need no such
feed and remain the deploy-today options.
"""
import json
import os
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SVC = os.path.dirname(HERE)
DATA = os.path.join(SVC, "training_data", "field_visit_pointintime.parquet")
OUTDIR = os.path.join(SVC, "finalised_models_v1", "visit_recovery_pointintime")
VERSION = "visit-recovery-pointintime-v2-47feat-%s" % date.today().isoformat()


def main():
    from catboost import CatBoostClassifier, Pool
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

    m = pd.read_parquet(DATA)
    # Align to Model 1's validated 47-feature set: drop the 6 fields Model 1 rejected as weak
    # (borrower_age, product_type, cash/upi channel-mix) plus dpd_bucket (redundant with dpd).
    # Bake-off confirmed this costs only -0.002 AUC (0.854 -> 0.851) and removes dubious/unfair
    # fields, keeping Model 4's recovery model consistent with Model 1.
    DROP_WEAK = ["borrower_age", "cash_share_6m", "cash_share_change",
                 "payments_per_instalment_6m", "product_type", "upi_share_6m", "dpd_bucket"]
    feats = [c for c in m.columns if c not in ("loan_id", "visit_date", "label") and c not in DROP_WEAK]
    cats = [c for c in feats if not pd.api.types.is_numeric_dtype(m[c])]
    X = m[feats].copy()
    for c in cats:
        X[c] = X[c].astype(str).fillna("NA")
    y = m["label"].astype(int).values
    groups = m["loan_id"].values
    base = float(y.mean())
    params = dict(iterations=400, depth=4, learning_rate=0.05, l2_leaf_reg=6, random_seed=42, verbose=0)

    oof = np.zeros(len(m))
    for tr, te in GroupKFold(5).split(X, y, groups):
        c = CatBoostClassifier(**params)
        c.fit(Pool(X.iloc[tr], y[tr], cat_features=cats))
        oof[te] = c.predict_proba(Pool(X.iloc[te], cat_features=cats))[:, 1]
    auc = roc_auc_score(y, oof); ap = average_precision_score(y, oof); brier = brier_score_loss(y, oof)
    d = pd.DataFrame({"y": y, "p": oof}).sort_values("p", ascending=False)
    lift = float(d.iloc[:max(1, len(d)//10)]["y"].mean() / base)
    hi = float(np.quantile(oof, 0.80)); md = float(np.quantile(oof, 0.50))
    def band(p): return "High" if p >= hi else ("Medium" if p >= md else "Low")
    m["_b"] = [band(p) for p in oof]
    rates = {b: {"n": int((m["_b"] == b).sum()),
                 "recovery_rate": round(float(m.loc[m["_b"] == b, "label"].mean()), 3)}
             for b in ["High", "Medium", "Low"]}

    final = CatBoostClassifier(**params)
    final.fit(Pool(X, y, cat_features=cats))
    os.makedirs(OUTDIR, exist_ok=True)
    # back up the previous (54-feature) artefact before overwriting, for provenance/rollback
    import shutil
    for src, dst in [("recovery_catboost_v1.cbm", "recovery_catboost_54feat_v1.cbm"),
                     ("meta.json", "meta_54feat_v1.json")]:
        sp = os.path.join(OUTDIR, src)
        if os.path.exists(sp) and not os.path.exists(os.path.join(OUTDIR, dst)):
            shutil.copy2(sp, os.path.join(OUTDIR, dst))
    final.save_model(os.path.join(OUTDIR, "recovery_catboost_v1.cbm"))
    meta = {
        "version": VERSION, "features": feats, "cat_features": cats,
        "feature_source": "model1_training_snapshots (as-of the visit date)",
        "bands": [["High", round(hi, 4)], ["Medium", round(md, 4)], ["Low", 0.0]],
        "n_train": int(len(m)), "n_loans": int(m["loan_id"].nunique()),
        "base_recovery_rate": round(base, 3),
        "cv_auc": round(auc, 3), "cv_pr_auc": round(ap, 3), "cv_brier": round(brier, 3),
        "cv_top_decile_lift": round(lift, 2), "cv_method": "GroupKFold by loan (5-fold)",
        "band_recovery_rates": rates,
        "leakage_controls": "dropped label_*, y_*, split, *label*, month_of_year, day_of_month; "
                            "verified AUC decays with as-of lag (0d 0.90 -> 60d 0.81) and top "
                            "features are payment-behaviour/delinquency state.",
        "feature_note": "47 features = Model 1's validated kept set, as-of the visit date. The 6 "
                        "fields Model 1 rejected (borrower_age, product_type, cash/upi channel-mix) "
                        "and dpd_bucket (redundant with dpd) were removed; a GroupKFold bake-off "
                        "across 7 learners confirmed CatBoost wins and the trim costs only ~0.002 AUC.",
        "bakeoff": "CatBoost 0.851 (chosen) ~= ensemble 0.851 > histGBM/xgb/lgbm 0.848 > RF 0.847 "
                   "> logreg 0.811; single CatBoost chosen (best Brier, one model, native cats).",
        "serving_note": "score on a customer's CURRENT Model-1 snapshot; Model 1 produces these daily.",
    }
    json.dump(meta, open(os.path.join(OUTDIR, "meta.json"), "w", encoding="utf-8"), indent=2)

    print("=== POINT-IN-TIME MODEL FINALISED ===")
    print("version:", VERSION)
    print("n %d (%d loans) | base %.1f%% | CV AUC %.3f | PR-AUC %.3f | Brier %.3f | lift %.2fx"
          % (len(m), m["loan_id"].nunique(), 100 * base, auc, ap, brier, lift))
    print("bands: High>=%.3f Medium>=%.3f" % (hi, md))
    for b in ["High", "Medium", "Low"]:
        print("  %-6s n=%-4d real recovery %.1f%%" % (b, rates[b]["n"], 100 * rates[b]["recovery_rate"]))
    print("features: %d point-in-time (Model-1 as-of visit date)" % len(feats))
    print("saved:", os.path.join(OUTDIR, "recovery_catboost_v1.cbm"))


if __name__ == "__main__":
    main()
