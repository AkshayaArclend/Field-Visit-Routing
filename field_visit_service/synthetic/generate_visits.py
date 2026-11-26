# -*- coding: utf-8 -*-
"""Synthetic field-visit log generator (Model 4, F19) - stands in for the flywheel.

No real visit data exists. This simulates ~90 days of the collector app already running: for each
eligible borrower it generates a realistic VISIT EVENT with the exact schema from the Field-Visit
Logging Spec - doorstep GPS, disposition, amount collected, timestamps - and derives the two
things the flywheel would produce for free:

  1. ROOFTOP COORDINATES  : the centroid jittered to a believable door location (+ GPS accuracy).
  2. paid_after_visit LABEL: did a meaningful payment land within 30 days of the visit.

The label is driven by a causal process (was the borrower found -> met -> disposition -> payment),
with a visit-uplift and irreducible noise, so a model learning borrower-features -> label has a
realistic, achievable-but-imperfect ceiling. This is DUMMY data: the moment the real field_visits
table exists, point the pipeline at it and nothing else changes.

Outputs (to training_data/):
  field_visits_synthetic.parquet   full visit records + all borrower columns + `recovered` label
  address_points_synthetic.parquet rooftop coordinates per customer
"""
from __future__ import annotations

import datetime as dt
import os

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # field_visit_service/
SRC = os.path.join(HERE, "training_data", "field_visit_customers.parquet")
OUT_VISITS = os.path.join(HERE, "training_data", "field_visits_synthetic.parquet")
OUT_POINTS = os.path.join(HERE, "training_data", "address_points_synthetic.parquet")
SEED = 20261116


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _n01(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


def generate():
    rng = np.random.default_rng(SEED)
    df = pd.read_parquet(SRC)
    df = df[_num(df["visit_eligible"]).fillna(0) == 1].copy().reset_index(drop=True)
    df = df[df["geo_level"].astype(str) != "none"].reset_index(drop=True)
    n = len(df)

    # ---- 1. rooftop coordinates: jitter the centroid within (a fraction of) its uncertainty ----
    lat = _num(df["best_lat"]).fillna(23.0).values
    lon = _num(df["best_lon"]).fillna(80.0).values
    unc_km = _num(df["geo_uncertainty_km"]).fillna(10).clip(0.3, 40).values
    sigma_deg = (np.minimum(unc_km, 8.0) / 111.0) * 0.45           # spread inside the pin
    roof_lat = lat + rng.normal(0, 1, n) * sigma_deg
    roof_lon = lon + rng.normal(0, 1, n) * sigma_deg
    gps_acc = rng.integers(5, 60, n)                               # a real GPS fix, metres

    # ---- 2. visit execution: found -> met ----
    pin_valid = _num(df.get("pin_valid")).fillna(0).values
    mobile_valid = _num(df.get("mobile_valid")).fillna(0).values
    same_addr = _num(df.get("customers_at_same_address")).fillna(1).values

    # recency is defined early so reachability can depend on it (engaged borrowers are more
    # reachable - a realistic, learnable signal, not pure noise)
    dslp = _num(df.get("days_since_last_payment"))
    rec = (1.0 - _n01(dslp.fillna(540), 0, 365)).values

    p_found = np.clip(0.76 + 0.10 * pin_valid - 0.16 * _n01(unc_km, 5, 40)
                      + 0.05 * (df["geo_level"].astype(str).values == "pin")
                      + 0.10 * rec, 0.25, 0.97)
    found = rng.random(n) < p_found
    p_met = np.clip(0.58 + 0.12 * mobile_valid + 0.05 * (same_addr > 1) + 0.22 * rec, 0.15, 0.92)
    met = found & (rng.random(n) < p_met)

    # ---- 3. latent pay-propensity if met (real drivers) ----
    pm = _num(df.get("promises_made")).fillna(0).values
    prom = np.where(pm > 0, _num(df.get("promise_kept_rate")).fillna(0.0).values, 0.30)
    tot = _num(df.get("total_outstanding")).replace(0, np.nan)
    pr = (_num(df.get("principal_outstanding")) / tot).clip(0, 1).fillna(0.5).values
    cap = np.where(_num(df.get("bureau_other_lender_outstanding")).fillna(0).values > 0, 1.0, 0.30)
    cib = pd.Series(_n01(_num(df.get("cibil_score")), 300, 820)).fillna(0.40).values
    dpd_pen = _n01(_num(df.get("dpd_est_max")).fillna(0), 0, 180).values

    q = expit(-0.6 + 2.2 * rec + 1.1 * prom + 0.7 * pr + 0.6 * cap + 0.5 * cib
              - 1.5 * dpd_pen + 1.2 * rec * prom + rng.normal(0, 0.50, n))   # pay chance if met

    # ---- 4. disposition ----
    emi = _num(df.get("emi_total")).fillna(0).values
    arr = _num(df.get("arrears_est")).fillna(0).values
    disp = np.empty(n, dtype=object)
    amt = np.zeros(n)
    u = rng.random(n)
    for i in range(n):
        if not found[i]:
            disp[i] = rng.choice(["Premises Locked", "Not Found", "Wrong Address"], p=[0.45, 0.35, 0.20])
        elif not met[i]:
            disp[i] = rng.choice(["Premises Locked", "Not Found"], p=[0.6, 0.4])
        else:
            qi = q[i]
            if u[i] < 0.34 * qi:
                disp[i] = "Paid"; amt[i] = min(arr[i] if arr[i] > 0 else emi[i], emi[i] * rng.uniform(0.8, 2.0))
            elif u[i] < 0.34 * qi + 0.12 * qi + 0.04:
                disp[i] = "Part-Paid"; amt[i] = emi[i] * rng.uniform(0.2, 0.7)
            elif u[i] < 0.34 * qi + 0.12 * qi + 0.04 + 0.22:
                disp[i] = "PTP"
            else:
                disp[i] = "Refused"

    # ---- 5. the LABEL: paid_after_visit within 30 days ----
    p_post = np.where(np.isin(disp, ["Paid", "Part-Paid"]), 1.0,
             np.where(disp == "PTP", np.clip(0.45 * q + 0.08, 0, 0.9),
             np.where(disp == "Refused", 0.06,
             np.where(met, 0.15 * q, 0.04))))
    recovered = (rng.random(n) < p_post).astype(int)

    # ---- 6. assemble the visit records (logging-spec schema) + keep all borrower columns ----
    today = dt.date(2026, 11, 15)
    days_ago = rng.integers(1, 90, n)
    check_in = [dt.datetime.combine(today - dt.timedelta(days=int(d)),
                                    dt.time(int(h), int(m))).isoformat()
                for d, h, m in zip(days_ago, rng.integers(9, 19, n), rng.integers(0, 60, n))]
    dwell = rng.integers(6, 35, n)

    out = df.copy()
    out["visit_id"] = ["FV%07d" % i for i in range(n)]
    out["collector_id"] = ["COL-%s-%03d" % (str(s)[:3].upper() or "XXX", c)
                           for s, c in zip(df["state"].astype(str), rng.integers(1, 40, n))]
    out["check_in_ts"] = check_in
    out["check_in_lat"] = np.round(roof_lat, 6)
    out["check_in_lon"] = np.round(roof_lon, 6)
    out["gps_accuracy_m"] = gps_acc
    out["disposition"] = disp
    out["amount_collected"] = np.round(amt, 2)
    out["payment_mode"] = np.where(amt > 0, rng.choice(["cash", "upi", "cheque"], n), None)
    out["visit_dwell_min"] = dwell
    out["met_borrower"] = met.astype(int)
    out["found_premises"] = found.astype(int)
    out["recovered"] = recovered            # <- the training label (paid_after_visit)

    out.to_parquet(OUT_VISITS, index=False)

    pts = pd.DataFrame({
        "customer_id": df["customer_id"].values,
        "rooftop_lat": np.round(roof_lat, 6), "rooftop_lon": np.round(roof_lon, 6),
        "gps_accuracy_m": gps_acc, "source": "synthetic_visit_gps",
        "captured_at": check_in})
    pts.to_parquet(OUT_POINTS, index=False)

    # ---- report ----
    import collections
    print("generated %d synthetic visits" % n)
    print("  found_premises: %.1f%%   met_borrower: %.1f%%" % (100 * found.mean(), 100 * met.mean()))
    print("  dispositions:", dict(collections.Counter(disp)))
    print("  paid_after_visit (label) base rate: %.3f" % recovered.mean())
    print("  distinct rooftop points: %d (vs %d centroid points before)"
          % (pd.Series(list(zip(np.round(roof_lat, 5), np.round(roof_lon, 5)))).nunique(),
             pd.Series(list(zip(np.round(lat, 5), np.round(lon, 5)))).nunique()))
    print("  wrote", OUT_VISITS)
    print("  wrote", OUT_POINTS)


if __name__ == "__main__":
    generate()
