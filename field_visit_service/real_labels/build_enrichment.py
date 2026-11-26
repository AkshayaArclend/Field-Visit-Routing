# -*- coding: utf-8 -*-
"""Build the serving enrichment from the real FIELD_VISIT tags (customer_tags).

Produces, per customer in the book, three operational facts that Model 4 could not get from
the core-banking export alone:

  last_disposition  - the outcome of the customer's most recent field visit (main_tag). Drives the
                      planner's visit-outcome rules (already-paid / moved -> verify, don't re-visit).
  last_visit_date   - when that last visit happened.
  last_collector    - who made it (tagged_by).
  collector_id      - the collector to assign this customer to tomorrow: their last collector if we
                      have one, else the collector who most often works that pincode, else unassigned.

Join path (verified): customer_tags.loan_account_number (VL...) == field_visit_customers.account_nos.
Output: training_data/field_visit_enrichment.parquet  (keyed by customer_id) + a small summary json.

    python -m real_labels.build_enrichment
"""
from __future__ import annotations
import os, re, json, glob
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # field_visit_service/
DEFAULT_SQL = os.path.join(os.path.expanduser("~"), "Downloads",
                           "_SELECT_ld_loan_account_number_cu_customer_code_ct_id_ct_loan_id_202611171301.sql")
BOOK = glob.glob(os.path.join(HERE, "training_data", "field_visit_customers*.parquet"))
OUT = os.path.join(HERE, "training_data", "field_visit_enrichment.parquet")
OUT_JSON = os.path.join(HERE, "real_labels", "enrichment_summary.json")

# column positions in the exported VALUES tuples (0-indexed)
C_VL, C_MAIN, C_SUB, C_BY, C_SRC, C_CREATED = 0, 4, 5, 7, 8, 14


def _val(s: str):
    s = s.strip()
    return None if s == "" or s.upper() == "NULL" else s


def parse_values(txt: str):
    """Robustly split a SQL `VALUES (...),(...)` block into field lists, honouring single-quoted
    strings with '' escapes and embedded commas/newlines (remarks contain both)."""
    i = txt.upper().find("VALUES")
    s = txt[i + 6:] if i >= 0 else txt
    rows, cur, field = [], [], []
    in_str, depth, k, n = False, 0, 0, len(s)
    while k < n:
        ch = s[k]
        if in_str:
            if ch == "'":
                if k + 1 < n and s[k + 1] == "'":
                    field.append("'"); k += 2; continue
                in_str = False
            else:
                field.append(ch)
            k += 1; continue
        if ch == "'":
            in_str = True
        elif ch == "(":
            depth += 1
            if depth == 1:
                cur, field = [], []
        elif ch == ")":
            if depth == 1:
                cur.append(_val("".join(field))); field = []; rows.append(cur)
            depth -= 1
        elif ch == "," and depth == 1:
            cur.append(_val("".join(field))); field = []
        elif depth >= 1:
            field.append(ch)
        k += 1
    return rows


def load_tags(sql_path: str) -> pd.DataFrame:
    txt = open(sql_path, encoding="utf-8", errors="replace").read()
    rows = parse_values(txt)
    recs = []
    for r in rows:
        if len(r) <= C_CREATED or not r[C_VL]:
            continue
        recs.append({"loan_account_number": r[C_VL], "main_tag": r[C_MAIN], "sub_tag": r[C_SUB],
                     "tagged_by": r[C_BY], "source": r[C_SRC], "created_at": r[C_CREATED]})
    df = pd.DataFrame(recs)
    df = df[df["source"].fillna("").str.upper() == "FIELD_VISIT"].copy()
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    return df


def build():
    tags = load_tags(DEFAULT_SQL)
    book = pd.read_parquet(BOOK[0])[["customer_id", "account_nos", "pin", "district", "state"]].copy()
    book["account_nos"] = book["account_nos"].astype(str)
    vl2c = dict(zip(book["account_nos"], book["customer_id"]))
    tags["customer_id"] = tags["loan_account_number"].map(vl2c)
    matched = tags[tags["customer_id"].notna()].copy()

    # --- last visit per customer (latest created_at) ---
    matched = matched.sort_values("created_at")
    last = matched.groupby("customer_id").tail(1).set_index("customer_id")
    enr = pd.DataFrame(index=book["customer_id"].values)
    enr.index.name = "customer_id"
    enr["last_disposition"] = last["main_tag"].reindex(enr.index)
    enr["last_sub_tag"] = last["sub_tag"].reindex(enr.index)
    enr["last_visit_date"] = last["created_at"].reindex(enr.index).dt.date.astype("string")
    enr["last_collector"] = last["tagged_by"].reindex(enr.index)

    # --- collector footprint: who works each pincode (most visits) ---
    m2 = matched.merge(book[["customer_id", "pin"]], on="customer_id", how="left")
    pin_collector = (m2.dropna(subset=["tagged_by", "pin"])
                       .groupby(["pin", "tagged_by"]).size().reset_index(name="n")
                       .sort_values(["pin", "n"], ascending=[True, False])
                       .groupby("pin").head(1).set_index("pin")["tagged_by"])
    book_pin = book.set_index("customer_id")["pin"].reindex(enr.index)
    dominant = book_pin.map(pin_collector)

    # --- collector_id: last collector -> pincode's dominant collector -> unassigned ---
    enr["collector_id"] = enr["last_collector"].fillna(dominant)
    enr["collector_source"] = ["last_visit" if pd.notna(lc) else
                               ("pincode_default" if pd.notna(d) else "unassigned")
                               for lc, d in zip(enr["last_collector"], dominant)]
    enr = enr.reset_index()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    enr.to_parquet(OUT, index=False)

    summ = {
        "sql": DEFAULT_SQL,
        "field_visit_tags": int(len(tags)),
        "tags_matched_to_book": int(len(matched)),
        "customers_in_book": int(len(book)),
        "customers_with_last_disposition": int(enr["last_disposition"].notna().sum()),
        "disposition_distribution": {str(k): int(v) for k, v in
                                     enr["last_disposition"].value_counts().items()},
        "customers_with_collector": int(enr["collector_id"].notna().sum()),
        "collector_source": {str(k): int(v) for k, v in enr["collector_source"].value_counts().items()},
        "distinct_collectors": int(enr["collector_id"].nunique()),
        "out": OUT,
    }
    json.dump(summ, open(OUT_JSON, "w"), indent=2, default=str)
    print(json.dumps(summ, indent=2, default=str))


ENRICH_COLS = ["last_disposition", "last_sub_tag", "last_visit_date", "last_collector",
               "collector_id", "collector_source"]


def apply_enrichment(df: pd.DataFrame, path: str = OUT) -> pd.DataFrame:
    """Left-join the real-visit enrichment (disposition + collector) onto the serving book by
    customer_id. Safe no-op if the enrichment file isn't built yet or customer_id is missing."""
    if "customer_id" not in df.columns or not os.path.exists(path):
        return df
    try:
        enr = pd.read_parquet(path)
    except Exception:
        return df
    keep = ["customer_id"] + [c for c in ENRICH_COLS if c in enr.columns]
    df = df.copy()
    df["customer_id"] = df["customer_id"].astype(str)
    enr["customer_id"] = enr["customer_id"].astype(str)
    drop = [c for c in enr.columns if c in df.columns and c != "customer_id"]
    if drop:
        df = df.drop(columns=drop)
    return df.merge(enr[keep], on="customer_id", how="left")


if __name__ == "__main__":
    build()
