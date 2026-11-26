# -*- coding: utf-8 -*-
"""Model 1 -> Model 4 feature feed for the point-in-time recovery model (CV AUC 0.854).

The point-in-time model scores on a customer's CURRENT Model-1 snapshot (payment-behaviour /
delinquency state), not on the field-visit export's own columns. This builds that feed: for each
customer in the book, pull their LATEST Model-1 snapshot and keep the model's feature columns.

Bridge (all verified earlier):
    field_visit_customers.account_nos (VL...) -> vl_to_coreid (VL -> core loan id)
    -> model1_training_snapshots (latest row per loan id) -> the point-in-time feature columns.

Output: training_data/field_visit_pit_features.parquet (customer_id + the model's feature cols).
Customers without a bridge simply have no row -> the scorer falls back to the scorecard for them.

    python -m real_labels.build_pit_serving
"""
from __future__ import annotations
import os, json, glob
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # field_visit_service/
COLLECTIONS = os.path.dirname(os.path.dirname(HERE))                        # Collections/
SNAP = os.path.join(COLLECTIONS, "A_M1_No credit", "model1_training_snapshots.parquet")
VL2C = os.path.join(HERE, "real_labels", "vl_to_coreid.parquet")
BOOK = glob.glob(os.path.join(HERE, "training_data", "field_visit_customers*.parquet"))
META = os.path.join(HERE, "finalised_models_v1", "visit_recovery_pointintime", "meta.json")
OUT = os.path.join(HERE, "training_data", "field_visit_pit_features.parquet")
OUT_JSON = os.path.join(HERE, "real_labels", "pit_serving_summary.json")


def build():
    feats = json.load(open(META, encoding="utf-8"))["features"]
    book = pd.read_parquet(BOOK[0])[["customer_id", "account_nos"]].copy()
    book["account_nos"] = book["account_nos"].astype(str)
    vl2c = pd.read_parquet(VL2C)
    vl2c["vl"] = vl2c["vl"].astype(str); vl2c["core_id"] = vl2c["core_id"].astype(str)
    # customer_id -> core loan id
    cust_core = book.merge(vl2c, left_on="account_nos", right_on="vl", how="inner")[["customer_id", "core_id"]]

    # latest Model-1 snapshot per core loan id
    cols = ["loan_id", "snapshot_date"] + [f for f in feats]
    snap = pd.read_parquet(SNAP, columns=[c for c in cols if c])
    snap["loan_id"] = snap["loan_id"].astype(str)
    snap = snap.sort_values("snapshot_date").groupby("loan_id").tail(1)

    feed = cust_core.merge(snap, left_on="core_id", right_on="loan_id", how="inner")
    keep = ["customer_id"] + [f for f in feats if f in feed.columns]
    feed = feed[keep].drop_duplicates(subset=["customer_id"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    feed.to_parquet(OUT, index=False)

    missing = [f for f in feats if f not in feed.columns]
    summ = {"customers_in_book": int(len(book)),
            "bridged_to_core_id": int(cust_core["customer_id"].nunique()),
            "customers_with_pit_features": int(feed["customer_id"].nunique()),
            "feature_cols_available": len(keep) - 1, "features_expected": len(feats),
            "missing_feature_cols": missing, "snapshot_file": SNAP, "out": OUT}
    json.dump(summ, open(OUT_JSON, "w"), indent=2, default=str)
    print(json.dumps(summ, indent=2, default=str))


def apply_pit(df: pd.DataFrame, path: str = OUT) -> pd.DataFrame:
    """Left-join the point-in-time Model-1 feature feed onto the serving book by customer_id.
    For the one colliding column (days_since_last_payment) it coalesces: the Model-1 (point-in-time)
    value where available, else the book's. Safe no-op if the feed isn't built or customer_id missing."""
    if "customer_id" not in df.columns or not os.path.exists(path):
        return df
    try:
        pit = pd.read_parquet(path)
    except Exception:
        return df
    df = df.copy()
    df["customer_id"] = df["customer_id"].astype(str)
    pit["customer_id"] = pit["customer_id"].astype(str)
    collide = [c for c in pit.columns if c != "customer_id" and c in df.columns]
    pit = pit.rename(columns={c: c + "__pit" for c in collide})
    df = df.merge(pit, on="customer_id", how="left")
    for c in collide:
        df[c] = df[c + "__pit"].where(df[c + "__pit"].notna(), df[c])
        df = df.drop(columns=[c + "__pit"])
    return df


_PIT_INDEX = None


def pit_features_for(customer_id, path: str = OUT) -> dict:
    """Return the point-in-time Model-1 feature dict for one customer_id (or {} if not in the feed).
    Lets /predict score a KNOWN customer with the 0.854 model without the caller typing 54 features.
    Loaded once and cached; safe no-op if the feed file is absent."""
    global _PIT_INDEX
    if _PIT_INDEX is None:
        try:
            df = pd.read_parquet(path)
            df["customer_id"] = df["customer_id"].astype(str)
            _PIT_INDEX = {r["customer_id"]: {k: r[k] for k in df.columns if k != "customer_id"}
                          for _, r in df.iterrows()}
        except Exception:
            _PIT_INDEX = {}
    return dict(_PIT_INDEX.get(str(customer_id), {}))


if __name__ == "__main__":
    build()
