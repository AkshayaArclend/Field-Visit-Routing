# -*- coding: utf-8 -*-
"""End-to-end Model 4 run on the REAL customer book (Madhav's dry-run, our stack).

Takes field_visit_customers(in).csv - the live export, already carrying parsed address parts,
post-office-level positions (best_lat/best_lon + geo_level + uncertainty), household counts and
Model-1/Model-2 features - and runs the whole chain: score -> two-lane ECV -> OR-Tools route.

Then it measures the two things Madhav's overview claims ("covered clearly more money at risk with
noticeably less riding than working down a ranked list"), on the real positions:

  RIDING   - routed sequence travel vs the SAME stops in register order (per collector-territory).
  TARGETING- money-at-risk the routed plan covers vs a ranked list of equal door-count.

This is the honest parity check: same village/post-office geo precision Madhav has (his "place
matcher" position, our best_lat/best_lon), plus our recovery scorer on top - which his plan lacks.
Writes real_book_impact.json for the report. No external services, no customer PII leaves the box.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SVC = os.path.dirname(HERE)
sys.path.insert(0, SVC)

from field_visit.config import Config
from field_visit.planner import build_plans
from field_visit.routing import travel_time_matrix
from field_visit.scorer import build_scorer

BOOK = r"C:\Users\Akshaya\Downloads\field_visit_customers(in).csv"
OUT = os.path.join(HERE, "real_book_impact.json")
MAX_DOORS = 14


def main():
    df = pd.read_csv(BOOK, dtype=str, low_memory=False)
    cfg = Config()                      # scorer_kind defaults to the scorecard (deploy-today)
    scorer = build_scorer(cfg)

    stops = build_plans(df, scorer, max_doors=MAX_DOORS, route=True)
    inp = stops[stops["in_plan"] == True].copy()   # noqa: E712
    for c in ("ecv", "expected_recovery", "amount_base", "recovery_probability",
              "best_lat", "best_lon", "route_leg_min"):
        inp[c] = pd.to_numeric(inp[c], errors="coerce")
        stops[c] = pd.to_numeric(stops[c], errors="coerce")

    # ---------- RIDING: routed legs vs register order, same stops, per territory ----------
    model_tot = naive_tot = pairs = 0
    for terr, g in inp.groupby("territory"):
        g = g[g["best_lat"].notna() & g["best_lon"].notna()]
        if len(g) < 3:
            continue
        model_t = int(g["route_leg_min"].fillna(0).sum())          # depot->s1->...->sk
        reg = g.sort_values("case_id")                             # naive = register order
        coords = list(zip(reg["best_lat"].astype(float), reg["best_lon"].astype(float)))
        depot = (float(np.mean([c[0] for c in coords])), float(np.mean([c[1] for c in coords])))
        M = travel_time_matrix([depot] + coords)
        naive_t = sum(int(M[i, i + 1]) for i in range(len(coords)))
        model_tot += model_t; naive_tot += naive_t; pairs += 1

    riding = {
        "territories_compared": pairs,
        "routed_travel_min": int(model_tot),
        "register_order_travel_min": int(naive_tot),
        "riding_saved_pct": round(100 * (naive_tot - model_tot) / naive_tot, 1) if naive_tot else 0,
    }

    # ---------- TARGETING: money-at-risk the plan covers vs a ranked list of equal doors ----------
    # money-at-risk per case = Model-1 amount_at_risk (same source Madhav uses to value a visit).
    mar = pd.to_numeric(df.get("m1_amount_at_risk"), errors="coerce").fillna(0.0)
    df = df.assign(_mar=mar.values)
    key = df.set_index(df["customer_id"].astype(str))["_mar"]
    stops["_mar"] = stops["customer_id"].astype(str).map(key).fillna(0.0).values
    inp = stops[stops["in_plan"] == True]   # noqa: E712
    n_doors = int(len(inp))
    plan_mar = float(inp["_mar"].sum())
    # ranked list of the same size: top-n_doors cases by ECV across the whole eligible book
    ranked = stops.sort_values("ecv", ascending=False).head(n_doors)
    ranked_mar = float(ranked["_mar"].sum())
    # the plan also packs households + fits the day; the ranked list ignores both.

    targeting = {
        "cases_scored": int(len(stops)),
        "cases_in_plan": n_doors,
        "plan_money_at_risk_covered": round(plan_mar, 0),
        "equal_size_ranked_list_money_at_risk": round(ranked_mar, 0),
        "note": ("the routed plan spreads across collector-territories and fits each shift; the "
                 "ranked list is the naive 'work down the list' baseline of equal door-count."),
    }

    summary = {
        "source": "field_visit_customers(in).csv (real book)",
        "customers": int(len(df)),
        "scorer": scorer.version if hasattr(scorer, "version") else cfg.scorer_kind,
        "geo_precision": "post-office / pin centroid (same as Madhav's place matcher)",
        "territories": int(stops["territory"].nunique()),
        "households_packed": int((pd.to_numeric(df.get("customers_at_same_address"),
                                                 errors="coerce") > 1).sum()),
        "riding": riding,
        "targeting": targeting,
    }
    json.dump(summary, open(OUT, "w", encoding="utf-8"), indent=2)

    print("=== MODEL 4 END-TO-END ON THE REAL BOOK ===")
    print("customers: %d | territories: %d | scorer: %s"
          % (summary["customers"], summary["territories"], summary["scorer"]))
    print("in-plan doors: %d across %d territories" % (n_doors, stops["territory"].nunique()))
    print("\n-- RIDING (routed vs register order, %d territories of 3+ stops) --" % riding["territories_compared"])
    print("  routed travel        : %d min" % riding["routed_travel_min"])
    print("  register-order travel: %d min" % riding["register_order_travel_min"])
    print("  riding saved         : %.1f%%" % riding["riding_saved_pct"])
    print("\n-- TARGETING (money at risk covered) --")
    print("  plan covers          : Rs %s" % f"{targeting['plan_money_at_risk_covered']:,.0f}")
    print("  equal-size ranked list: Rs %s" % f"{targeting['equal_size_ranked_list_money_at_risk']:,.0f}")
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
