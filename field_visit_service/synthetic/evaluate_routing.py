# -*- coding: utf-8 -*-
"""Impact evaluation for Model 4 (F19) - does the model actually help? (on synthetic outcomes).

Uses the simulated visit outcomes (`recovered`) as ground truth to measure two things the model
claims to deliver:

  TARGETING - do the cases the model ranks high actually recover more? (ECV vs random selection,
              plus a decile lift table).
  ROUTING   - does the OR-Tools / NN+2opt sequence cut travel vs a naive register-order route,
              on the SAME stops?

Everything here is on synthetic data - it proves the machinery works and would deliver lift if the
label/coords were real. Writes results JSON for the report.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from field_visit.config import CONFIG
from field_visit.routing import travel_time_matrix

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(HERE, "data", "scores", "run_1.parquet")
VISITS = os.path.join(HERE, "training_data", "field_visits_synthetic.parquet")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "impact_results.json")


def main():
    stops = pd.read_parquet(RUN)
    v = pd.read_parquet(VISITS)[["customer_id", "recovered", "amount_collected"]]
    stops["customer_id"] = stops["customer_id"].astype(str)
    v["customer_id"] = v["customer_id"].astype(str)
    df = stops.merge(v, on="customer_id", how="left")
    df["recovered"] = df["recovered"].fillna(0).astype(int)
    df["amount_collected"] = df["amount_collected"].fillna(0.0)
    rng = np.random.default_rng(7)

    # ---------- TARGETING: two objectives, two rankings ----------
    # The score has two uses. Rank by recovery_probability to maximise WHO pays (recovery rate);
    # rank by ECV (prob x amount) to maximise RUPEES. We evaluate each against its own ground truth.
    base_rate = df["recovered"].mean()
    tot_rupees = df["amount_collected"].sum()

    def decile_lift(sort_col, outcome, base):
        d = df.sort_values(sort_col, ascending=False).reset_index(drop=True)
        dec = (np.arange(len(d)) / len(d) * 10).astype(int).clip(0, 9)
        rows = []
        for k in range(10):
            g = d[dec == k]
            rows.append(round(float(g[outcome].mean() / base), 2) if base else 0.0)
        return rows

    prob_rate_deciles = decile_lift("recovery_probability", "recovered", base_rate)
    ecv_rupee_deciles = decile_lift("ecv", "amount_collected", df["amount_collected"].mean())

    # per-territory: pick k by probability (recovery) and k by ECV (rupees) vs random k
    prob_sel, ecv_sel, rand_sel = [], [], []
    for terr, g in df.groupby("territory"):
        k = int((g["in_plan"] == True).sum())   # noqa: E712
        if not k:
            continue
        prob_sel += list(g.sort_values("recovery_probability", ascending=False).index[:k])
        ecv_sel += list(g.sort_values("ecv", ascending=False).index[:k])
        rand_sel += list(rng.choice(g.index.values, size=min(k, len(g)), replace=False))

    prob_rate = df.loc[prob_sel, "recovered"].mean()
    rand_rate = df.loc[rand_sel, "recovered"].mean()
    ecv_rupees = df.loc[ecv_sel, "amount_collected"].sum()
    rand_rupees = df.loc[rand_sel, "amount_collected"].sum()

    targeting = {
        "overall_recovery_rate": round(float(base_rate), 3),
        "recovery_rate_objective": {
            "rank_by": "recovery_probability",
            "prob_selected_rate": round(float(prob_rate), 3),
            "random_selected_rate": round(float(rand_rate), 3),
            "uplift_pct": round(100 * (prob_rate - rand_rate) / rand_rate, 1),
            "top_decile_lift": prob_rate_deciles[0], "decile_lifts": prob_rate_deciles},
        "rupees_objective": {
            "rank_by": "ecv",
            "ecv_selected_rupees": round(float(ecv_rupees), 0),
            "random_selected_rupees": round(float(rand_rupees), 0),
            "uplift_pct": round(100 * (ecv_rupees - rand_rupees) / rand_rupees, 1),
            "top_decile_lift": ecv_rupee_deciles[0], "decile_lifts": ecv_rupee_deciles},
        "note": ("ECV ranks by rupees-at-stake x odds, so it deliberately favours big-ticket, "
                 "lower-odds NPA cases - great for rupees, not for raw recovery rate. Rank by "
                 "probability when the goal is 'who pays', by ECV when it is 'how much'."),
    }

    # ---------- ROUTING ----------
    inp = df[df["in_plan"] == True]            # noqa: E712
    terr_sizes = inp.groupby("territory").size()
    sample_terrs = terr_sizes[terr_sizes >= 5].index.tolist()
    sample_terrs = sample_terrs[:150]
    model_tot, naive_tot, pairs = 0, 0, 0
    for terr in sample_terrs:
        g = inp[inp["territory"] == terr]
        if g["best_lat"].isna().any():
            continue
        # model travel = sum of the stored legs (depot -> s1 -> ... -> sk), no return
        model_t = int(g["route_leg_min"].fillna(0).sum())
        # naive travel = same stops in register (customer_id) order from the same depot
        reg = g.sort_values("customer_id")
        coords = list(zip(reg["best_lat"].astype(float), reg["best_lon"].astype(float)))
        depot = (float(np.mean([c[0] for c in coords])), float(np.mean([c[1] for c in coords])))
        M = travel_time_matrix([depot] + coords)
        naive_t = sum(int(M[i, i + 1]) for i in range(len(coords)))   # depot->s1->...->sk
        model_tot += model_t; naive_tot += naive_t; pairs += 1

    routing = {
        "territories_compared": pairs,
        "model_travel_min": int(model_tot), "naive_travel_min": int(naive_tot),
        "travel_saved_pct": round(100 * (naive_tot - model_tot) / naive_tot, 1) if naive_tot else 0,
    }

    res = {"note": "SYNTHETIC outcomes - proves the machinery; real lift needs real data.",
           "targeting": targeting, "routing": routing,
           "cases_scored": int(len(df)), "cases_in_plan": int(len(inp))}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    tA = targeting["recovery_rate_objective"]; tB = targeting["rupees_objective"]
    print("=== TARGETING (ground truth = synthetic outcomes) ===")
    print("  overall recovery rate            : %.1f%%" % (100 * base_rate))
    print("  [recovery rate] rank by probability:")
    print("     prob-selected   %.1f%%  vs  random %.1f%%   (+%.1f%%, top-decile lift %.2fx)"
          % (100 * tA["prob_selected_rate"], 100 * tA["random_selected_rate"],
             tA["uplift_pct"], tA["top_decile_lift"]))
    print("  [rupees] rank by ECV:")
    print("     ecv-selected Rs %s  vs  random Rs %s   (+%.1f%%, top-decile lift %.2fx)"
          % (f"{tB['ecv_selected_rupees']:,.0f}", f"{tB['random_selected_rupees']:,.0f}",
             tB["uplift_pct"], tB["top_decile_lift"]))
    print("=== ROUTING (OR-Tools/NN+2opt vs register order, %d territories) ===" % pairs)
    print("  optimised travel            : %d min" % model_tot)
    print("  naive (register) travel     : %d min" % naive_tot)
    print("  travel saved                : %.1f%%" % routing["travel_saved_pct"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
