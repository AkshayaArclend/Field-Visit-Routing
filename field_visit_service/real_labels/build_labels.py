# -*- coding: utf-8 -*-
"""Build the REAL field-visit recovery label from the live app's customer_tags export.

This is the first real-data step for Model 4. The app's `customer_tags` table (source =
FIELD_VISIT) is the real visit-outcome label we were missing. This module turns the raw
export (3,439 rows) into a clean, loan-level, JOIN-READY label table plus an analysis JSON.

IMPORTANT — the join dependency (not shortcuttable here):
    customer_tags is keyed by the APP's loan_id / case_id (range ~18..16,600), which is a
    DIFFERENT id space from the core-banking customer_id our features use. So this table is
    keyed by loan_id and cannot be merged to borrower features until the team provides the
    bridge (app loan/case -> account_number / customer_id). The moment that bridge arrives,
    joining this table to field_visit_customers is one line. Everything here is ready for it.

Usage:
    python -m real_labels.build_labels  [path-to-tableconvert.xlsx]
Defaults to the copy staged under real_labels/ if no path is given.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SRC = os.path.join(HERE, "customer_tags_field_visit.xlsx")
OUT_PARQUET = os.path.join(HERE, "field_visit_labels.parquet")
OUT_JSON = os.path.join(HERE, "label_analysis.json")

# --------------------------------------------------------------------------- label spec
# The recovery question Model 4 asks: "did a field visit recover money?"
#   positive = money is in; negative = money is NOT in; exclude = genuinely unresolved.
# Tags are normalised (upper, spaces/hyphens -> underscore) before lookup.
LABEL_MAP = {
    "ALREADY_PAID":   1,   # recovered
    "NON_CONTACTED":  0,   # couldn't reach -> no recovery
    "NON_CONTACTABLE": 0,
    "EMI_UNPAID":     0,   # still unpaid
    "REFUSE_TO_PAY":  0,   # refused
    "WRONG_NUMBER":   0,   # bad contact
    "CONTACTED":      0,   # reached, no payment recorded at visit
    # excluded (label = NaN): genuinely unresolved / not a pay-vs-no-pay outcome
    "PTP":            np.nan,   # promise, future outcome (only 20/169 ever get a follow-up tag)
    "RAISE_DISPUTE":  np.nan,   # debt validity in question, not a recovery outcome
    "VISITED":        np.nan,   # too vague
}

# remark patterns that suggest the payment was INDEPENDENT / pre-visit (attribution-weak)
INDEPENDENT_PAY = re.compile(
    r"e-?\s*nach|enach|auto\s*debit|auto-?debit|due\s*date|online\s*payment|bank\s*transfer|"
    r"foreclos|repo\s*sold|nach\b", re.I)


def norm_tag(x):
    return re.sub(r"[\s\-]+", "_", str(x).strip().upper())


def load(src):
    if src.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(src)
    else:
        raise SystemExit("Pass the tableconvert .xlsx (the clean export).")
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    need = ["loan_id", "case_id", "main_tag", "sub_tag", "remarks", "tagged_by",
            "overdue_at_tagging", "ptp_date", "created_at"]
    for c in need:
        if c not in df.columns:
            raise SystemExit("export missing column: %s (have %s)" % (c, list(df.columns)))
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df["tag_norm"] = df["main_tag"].map(norm_tag)
    df["label"] = df["tag_norm"].map(LABEL_MAP)
    df["remarks"] = df["remarks"].fillna("").astype(str)
    df["independent_pay"] = df["remarks"].str.contains(INDEPENDENT_PAY)
    return df


def build():
    src = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SRC
    if not os.path.exists(src):
        raise SystemExit("export not found: %s" % src)
    df = load(src)

    # ---- loan-level label: the LAST (most recent) visit outcome per loan ----
    df = df.sort_values("created_at")
    last = df.groupby("loan_id", as_index=False).tail(1).copy()
    any_paid = (df.assign(_p=(df["tag_norm"] == "ALREADY_PAID"))
                  .groupby("loan_id")["_p"].any().rename("any_already_paid"))
    nvis = df.groupby("loan_id").size().rename("n_visits")
    first_v = df.groupby("loan_id")["created_at"].min().rename("first_visit")
    labels = (last[["loan_id", "case_id", "tag_norm", "sub_tag", "label",
                    "overdue_at_tagging", "tagged_by", "created_at", "independent_pay"]]
              .rename(columns={"tag_norm": "outcome_tag", "tagged_by": "collector_id",
                               "created_at": "last_visit"}))
    labels = (labels.merge(nvis, on="loan_id").merge(first_v, on="loan_id")
                    .merge(any_paid, on="loan_id"))
    # visit-attributable recovery = positive AND remark does not scream "paid independently"
    labels["visit_attributable"] = np.where(
        (labels["label"] == 1) & (~labels["independent_pay"]), True,
        np.where(labels["label"] == 1, False, pd.NA))
    labels = labels.sort_values("loan_id").reset_index(drop=True)
    labels.to_parquet(OUT_PARQUET, index=False)

    # ---- analysis ----
    vc = df["tag_norm"].value_counts()
    lab = labels["label"]
    trainable = labels[labels["label"].notna()]
    pos = int((trainable["label"] == 1).sum())
    neg = int((trainable["label"] == 0).sum())
    paid = labels[labels["outcome_tag"] == "ALREADY_PAID"]
    indep = int(paid["independent_pay"].sum())
    # amount by outcome
    amt = (df.dropna(subset=["overdue_at_tagging"])
             .groupby("tag_norm")["overdue_at_tagging"].median().round(0).to_dict())
    # sub_tag reasons (structured, no ML needed)
    subs = (df.groupby(["tag_norm", "sub_tag"]).size().sort_values(ascending=False)
              .head(20))
    sub_reasons = [{"tag": k[0], "sub_tag": k[1], "n": int(v)} for k, v in subs.items()]
    # monthly trend of recovery rate (loan-level)
    labels["month"] = pd.to_datetime(labels["last_visit"]).dt.to_period("M").astype(str)
    monthly = (labels[labels["label"].notna()]
               .groupby("month")["label"].agg(["mean", "size"]))
    monthly_rate = {m: {"recovery_rate": round(float(r["mean"]), 3), "n": int(r["size"])}
                    for m, r in monthly.iterrows()}

    res = {
        "source_rows": int(len(df)),
        "unique_loans": int(df["loan_id"].nunique()),
        "unique_collectors": int(df["tagged_by"].nunique()),
        "date_range": [str(df["created_at"].min().date()), str(df["created_at"].max().date())],
        "tag_counts": {k: int(v) for k, v in vc.items()},
        "loan_level": {
            "loans": int(len(labels)),
            "trainable": int(len(trainable)),
            "positives": pos, "negatives": neg,
            "recovery_rate_trainable": round(pos / max(1, pos + neg), 3),
            "excluded_ambiguous": int(lab.isna().sum()),
            "repeat_visit_loans": int((labels["n_visits"] >= 2).sum()),
            "max_visits_on_a_loan": int(labels["n_visits"].max()),
        },
        "attribution": {
            "already_paid_loans": int(len(paid)),
            "flagged_independent_pay": indep,
            "pct_independent_of_paid": round(100 * indep / max(1, len(paid)), 1),
            "note": "ALREADY_PAID rows whose remark names e-NACH / due-date / auto-debit / "
                    "foreclosure / repo are likely NOT visit-caused; visit_attributable=False.",
        },
        "median_overdue_by_outcome": {k: float(v) for k, v in amt.items()},
        "sub_tag_reasons_top": sub_reasons,
        "monthly_recovery_rate": monthly_rate,
        "join_dependency": {
            "blocker": "customer_tags keyed by APP loan_id/case_id (~18..16600), not core customer_id.",
            "bridge": "app loan/case -> account_number ('VL...') -> field_visit_customers.account_nos -> customer_id.",
            "status": "label table is loan_id-keyed and JOIN-READY; needs the bridge export to merge to features.",
        },
        "label_map": {k: (None if (isinstance(v, float) and np.isnan(v)) else int(v))
                      for k, v in LABEL_MAP.items()},
        "outputs": {"labels_parquet": OUT_PARQUET, "analysis_json": OUT_JSON},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    # ---- console summary ----
    print("=== REAL field-visit label built ===")
    print("rows %d | loans %d | collectors %d | %s..%s"
          % (res["source_rows"], res["unique_loans"], res["unique_collectors"],
             res["date_range"][0], res["date_range"][1]))
    print("loan-level: %d trainable (%d pos / %d neg = %.1f%% recovery), %d excluded"
          % (res["loan_level"]["trainable"], pos, neg,
             100 * res["loan_level"]["recovery_rate_trainable"],
             res["loan_level"]["excluded_ambiguous"]))
    print("attribution: %d/%d ALREADY_PAID flagged paid-independently (%.1f%%)"
          % (indep, len(paid), res["attribution"]["pct_independent_of_paid"]))
    print("wrote", OUT_PARQUET)
    print("wrote", OUT_JSON)
    return res


if __name__ == "__main__":
    build()
