# -*- coding: utf-8 -*-
"""Materialise the EXACT real-label training dataset used in eval_real_label.py, and save it."""
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SVC = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(SVC, "models_we_tried", "research"))
from fv_features import CATEGORICAL, NUMERIC, load_prepared  # noqa
from eval_real_label import parse_tags, customer_label, POST_OUTCOME, DEFAULT_SQL  # noqa

OUT_PARQUET = os.path.join(HERE, "field_visit_realtrain.parquet")
OUT_CSV = r"C:\Users\Akshaya\Downloads\Model4-RealLabel-Training-Dataset.csv"
FEATURES = os.path.join(SVC, "training_data", "field_visit_customers.parquet")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SQL
    feat_raw = pd.read_parquet(FEATURES)
    feat_raw["customer_id"] = feat_raw["customer_id"].astype(str)
    tags = parse_tags(path)
    lab = customer_label(tags, feat_raw)

    df = load_prepared(FEATURES)
    df["customer_id"] = df["customer_id"].astype(str)
    df = df.merge(lab.rename("recovered"), left_on="customer_id", right_index=True, how="inner")
    df = df[df["recovered"].notna()].reset_index(drop=True)
    df["recovered"] = df["recovered"].astype(int)

    feats_all = [c for c in NUMERIC + CATEGORICAL if c in df.columns]
    # order: id, label, then features (mark leakage-prone ones)
    keep = ["customer_id", "recovered"] + feats_all
    out = df[keep].copy()
    out.to_parquet(OUT_PARQUET, index=False)
    out.to_csv(OUT_CSV, index=False)

    print("ROWS:", len(out), "| COLUMNS:", len(out.columns))
    print("label balance: recovered %d (%.1f%%) / not %d"
          % (int(out["recovered"].sum()), 100 * out["recovered"].mean(),
             int((out["recovered"] == 0).sum())))
    print("leakage-prone feats (dropped in the honest model):",
          sorted(set(feats_all) & POST_OUTCOME))
    print("\nFIRST 8 ROWS (key columns):")
    show = ["customer_id", "recovered", "state", "dpd_bucket_est", "arrears_est", "emi_total",
            "cibil_score", "promise_kept_rate", "m1_band_worst", "customers_at_same_address"]
    show = [c for c in show if c in out.columns]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out[show].head(8).to_string(index=False))
    print("\nALL COLUMNS:", list(out.columns))
    print("\nwrote parquet:", OUT_PARQUET)
    print("wrote csv    :", OUT_CSV)


if __name__ == "__main__":
    main()
