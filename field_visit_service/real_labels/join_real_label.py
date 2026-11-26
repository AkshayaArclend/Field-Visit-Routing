# -*- coding: utf-8 -*-
"""Attach the REAL recovery label to the borrower feature frame, via the loan->customer bridge.

This is the one command that turns Model 4 real once the team delivers the bridge export. It
joins:

    field_visit_labels.parquet   (loan_id -> recovered, from build_labels.py)
      -> BRIDGE  (loan_id -> account_number 'VL...')              [team export]
      -> field_visit_customers   (account_nos 'VL...' -> customer_id, + all features)

and writes training_data/field_visit_customers_reallabel.parquet with a real `recovered`
column. From there the EXISTING bake-off / finalize run unchanged:

    python models_we_tried/research/fv_finalize.py training_data/field_visit_customers_reallabel.parquet

Because no real bridge exists yet, `--smoke` fabricates one from the feature frame's own
account numbers to PROVE the whole path runs end-to-end (join -> frame -> trains). Smoke metrics
are meaningless by construction and nothing is saved over the finalised model.

Usage:
    python -m real_labels.join_real_label --bridge bridge.csv      # real: needs (loan_id, account_number)
    python -m real_labels.join_real_label --smoke                  # prove the plumbing, no real data
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SVC = os.path.dirname(HERE)
LABELS = os.path.join(HERE, "field_visit_labels.parquet")
FEATURES = os.path.join(SVC, "training_data", "field_visit_customers.parquet")
OUT = os.path.join(SVC, "training_data", "field_visit_customers_reallabel.parquet")
VL = re.compile(r"VL\d{6,}")


def vl_tokens(x):
    return VL.findall(str(x)) if pd.notna(x) else []


def load_features():
    df = pd.read_parquet(FEATURES) if os.path.exists(FEATURES) else \
        pd.read_csv(os.path.join(SVC, "training_data", "field_visit_customers.csv"), dtype=str)
    df["customer_id"] = df["customer_id"].astype(str)
    return df


def vl_to_customer(features):
    """Map every VL account number -> customer_id from the feature frame."""
    m = {}
    for _, r in features.iterrows():
        for t in vl_tokens(r.get("account_nos")):
            m[t] = str(r["customer_id"])
    return m


def customer_label(labels, bridge, features):
    """labels(loan_id) -> bridge(loan_id->account_number) -> VL -> customer_id -> recovered.
    A customer with several loans gets recovered = max label (recovered if ANY visit recovered)."""
    vl2c = vl_to_customer(features)
    b = bridge.copy()
    b["loan_id"] = b["loan_id"].astype(labels["loan_id"].dtype, errors="ignore")
    j = labels.merge(b, on="loan_id", how="inner")
    j["account_number"] = j["account_number"].astype(str).str.extract(r"(VL\d{6,})", expand=False)
    j["customer_id"] = j["account_number"].map(vl2c)
    j = j.dropna(subset=["customer_id", "label"])
    per_cust = j.groupby("customer_id")["label"].max()            # any-recovered
    return per_cust, j


def make_smoke_bridge(labels, features):
    """Fabricate loan_id -> account_number by sampling real VL accounts. PROOF ONLY."""
    accs = sorted({t for _, r in features.iterrows() for t in vl_tokens(r.get("account_nos"))})
    rng = np.random.default_rng(0)
    pick = rng.choice(accs, size=len(labels), replace=True)
    return pd.DataFrame({"loan_id": labels["loan_id"].values, "account_number": pick})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", help="CSV/parquet with columns (loan_id, account_number)")
    ap.add_argument("--smoke", action="store_true", help="fabricate a bridge to prove the pipeline")
    a = ap.parse_args()

    labels = pd.read_parquet(LABELS)
    labels = labels[labels["label"].notna()].copy()
    labels["label"] = labels["label"].astype(int)
    features = load_features()

    if a.smoke:
        bridge = make_smoke_bridge(labels, features)
        print("[SMOKE] fabricated bridge for %d label rows (FAKE mapping — metrics meaningless)" % len(bridge))
    elif a.bridge:
        bridge = pd.read_parquet(a.bridge) if a.bridge.endswith(".parquet") else pd.read_csv(a.bridge)
        bridge.columns = [c.strip().lower() for c in bridge.columns]
        assert {"loan_id", "account_number"} <= set(bridge.columns), "bridge needs (loan_id, account_number)"
        print("[REAL] bridge rows: %d" % len(bridge))
    else:
        raise SystemExit("pass --bridge <file> or --smoke")

    per_cust, joined = customer_label(labels, bridge, features)
    features["recovered"] = features["customer_id"].map(per_cust)
    matched = int(features["recovered"].notna().sum())
    print("join coverage: %d / %d customers carry a real label (%.1f%%); labels joined: %d"
          % (matched, len(features), 100 * matched / len(features), len(joined)))
    if matched:
        print("  label balance on matched: %d pos / %d neg (%.1f%% recovered)"
              % (int((features["recovered"] == 1).sum()), int((features["recovered"] == 0).sum()),
                 100 * features.loc[features["recovered"].notna(), "recovered"].mean()))

    if a.smoke:
        # prove the labelled frame TRAINS on the real-label schema (in-memory, nothing saved)
        import sys
        sys.path.insert(0, os.path.join(SVC, "models_we_tried", "research"))
        from fv_features import load_prepared, get_label, feature_columns, CATEGORICAL
        features.to_parquet(OUT, index=False)
        df = load_prepared(OUT)
        y, _, src = get_label(df)
        print("  get_label source on the frame: %s (real column picked up: %s)"
              % (src, "recovered" in df.columns))
        try:
            from catboost import CatBoostClassifier, Pool
            feats = feature_columns(df); cats = [c for c in CATEGORICAL if c in feats]
            m = df[y.notna() if hasattr(y, "notna") else np.isfinite(y)].copy()
            yy = (y[m.index] if hasattr(y, "index") else y).astype(int)
            X = m[feats].copy()
            for c in cats:
                X[c] = X[c].astype(str).fillna("NA")
            CatBoostClassifier(iterations=30, depth=4, verbose=0).fit(Pool(X, yy, cat_features=cats))
            print("  [SMOKE OK] frame joins -> get_label reads real column -> CatBoost trains. "
                  "Pipeline is plug-and-play; swap in the real bridge and run fv_finalize.")
        finally:
            if os.path.exists(OUT):
                os.remove(OUT)   # don't leave a fake-label frame around
    else:
        features.to_parquet(OUT, index=False)
        print("wrote", OUT)
        print("next: python models_we_tried/research/fv_finalize.py %s" % OUT)


if __name__ == "__main__":
    main()
