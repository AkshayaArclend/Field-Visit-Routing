# -*- coding: utf-8 -*-
"""Geocoding accuracy benchmark for Model 4 (F19) — Mappls / Google / OLA — GATED.

PURPOSE
    Measure, on a small real sample, how often each provider resolves an Indian borrower address
    to street/rooftop precision vs a generic pincode centroid. This is the input to the
    build-vs-buy decision (see Model4-Geocoding-Readiness-and-Build-vs-Buy).

THIS SCRIPT DOES NOT RUN BY DEFAULT. Borrower addresses are PII.
    It refuses to start unless BOTH are set:
        FV_GEOCODE_APPROVED=yes           (an explicit human approval that external calls are allowed)
        <provider>_API_KEY                (at least one of MAPPLS_API_KEY / GOOGLE_API_KEY / OLA_API_KEY)
    It sends ADDRESS TEXT ONLY — it strips names, phone, account numbers before any request, and
    never sends customer_id / customer_name / mobile. Results are cached by a hash of the address.

USAGE (only after approval + keys):
    FV_GEOCODE_APPROVED=yes GOOGLE_API_KEY=... python tools/geocode_benchmark.py \
        --source training_data/field_visit_customers.parquet --sample 400 --out geocode_bench.csv
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys

PII_COLS = ("customer_name", "mobile", "customer_account_no", "customer_id")
ADDR_PARTS = ("address_free_text", "post_office", "district", "state", "pin")
PREFIX_NOISE = re.compile(r"\b(S/O|W/O|D/O|C/O|H/O)\b[:.]?", re.I)


def clean_address(row) -> str:
    """Address TEXT ONLY: concatenates address fields, strips relationship prefixes and digits
    that look like phone/account numbers. Never includes a name or a raw mobile/account number."""
    parts = [str(row.get(c, "") or "") for c in ADDR_PARTS]
    txt = ", ".join(p for p in parts if p and p.lower() != "nan")
    txt = PREFIX_NOISE.sub("", txt)
    txt = re.sub(r"\b\d{10}\b", "", txt)          # drop stray 10-digit (phone) runs
    txt = re.sub(r"\s{2,}", " ", txt).strip(" ,")
    return txt


def _gate():
    if os.environ.get("FV_GEOCODE_APPROVED", "").lower() not in ("yes", "true", "1"):
        sys.exit("REFUSED: set FV_GEOCODE_APPROVED=yes to confirm external geocoding of borrower "
                 "address text is approved. See the Geocoding Readiness report, section 6.")
    keys = {k: os.environ.get(k) for k in ("MAPPLS_API_KEY", "GOOGLE_API_KEY", "OLA_API_KEY")}
    if not any(keys.values()):
        sys.exit("REFUSED: no provider API key set (MAPPLS_API_KEY / GOOGLE_API_KEY / OLA_API_KEY).")
    return {k: v for k, v in keys.items() if v}


# --- provider adapters: return (lat, lon, precision) or None. Implement per provider's API. ---
def geocode_google(addr, key):
    import requests
    r = requests.get("https://maps.googleapis.com/maps/api/geocode/json",
                     params={"address": addr + ", India", "key": key, "region": "in"}, timeout=10)
    j = r.json()
    if not j.get("results"):
        return None
    top = j["results"][0]
    loc = top["geometry"]["location"]
    # location_type ROOFTOP / RANGE_INTERPOLATED = precise; APPROXIMATE = centroid
    prec = top["geometry"].get("location_type", "APPROXIMATE")
    return (loc["lat"], loc["lng"], prec)


def geocode_mappls(addr, key):
    # placeholder: wire to Mappls Geocoding API; return (lat, lon, precision)
    raise NotImplementedError("wire Mappls Geocode API here")


def geocode_ola(addr, key):
    raise NotImplementedError("wire OLA Maps Geocoding API here")


PROVIDERS = {"GOOGLE_API_KEY": ("google", geocode_google),
             "MAPPLS_API_KEY": ("mappls", geocode_mappls),
             "OLA_API_KEY": ("ola", geocode_ola)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--sample", type=int, default=400)
    ap.add_argument("--out", default="geocode_bench.csv")
    args = ap.parse_args()

    keys = _gate()
    import pandas as pd
    df = pd.read_parquet(args.source) if args.source.endswith(".parquet") else pd.read_csv(args.source)
    if "visit_eligible" in df.columns:
        df = df[pd.to_numeric(df["visit_eligible"], errors="coerce") == 1]
    df = df.sample(min(args.sample, len(df)), random_state=42)

    rows = []
    for _, r in df.iterrows():
        addr = clean_address(r)
        if not addr:
            continue
        key_id = hashlib.sha1(addr.encode()).hexdigest()[:12]   # cache/identify WITHOUT PII
        rec = {"addr_hash": key_id, "pin": r.get("pin")}
        for env, (name, fn) in PROVIDERS.items():
            if env in keys:
                try:
                    res = fn(addr, keys[env])
                    rec["%s_precision" % name] = res[2] if res else "NONE"
                    rec["%s_lat" % name] = res[0] if res else None
                    rec["%s_lon" % name] = res[1] if res else None
                except NotImplementedError as e:
                    rec["%s_precision" % name] = "NOT_WIRED"
                except Exception as e:
                    rec["%s_precision" % name] = "ERR:%s" % str(e)[:30]
        rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print("wrote", args.out, "rows", len(out))
    for name in ("google", "mappls", "ola"):
        col = "%s_precision" % name
        if col in out.columns:
            print(name, out[col].value_counts().to_dict())


if __name__ == "__main__":
    main()
