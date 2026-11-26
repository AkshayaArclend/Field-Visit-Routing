# -*- coding: utf-8 -*-
"""Day-plan builder (Model 4, F19) - the operations-research half.

Takes the eligible case pool + the recovery scorer and produces an ordered per-collector
day-plan. The design (see Model4-Field-Visit-Routing-Approach): targeting first, cluster-based
allocation. At centroid-level coordinates, clustering IS the routing - no Valhalla / OR-Tools
in v1.

Pipeline:
  1. eligibility : visit_eligible == 1; geo_level == 'none' kept but flagged not-routable.
  2. recovery    : scorer -> recovery_probability + band.
  3. ECV         : two lanes pick the amount base; ECV = recovery_probability * amount_base.
                     early (0-89 DPD)  amount_base = emi_total      (cure value)
                     NPA   (90+ DPD)   amount_base = arrears_est    (overdue we can recover)
                   The trained model covers both lanes (F1 is just a feature), which supersedes
                   the interim rule-based early formula in the approach doc.
  4. cluster     : group by geo_cluster / post_office; cluster score = sum(ECV) * density_boost.
  5. pack        : per collector-territory, take the top clusters until the door cap (<=14),
                   order stops inside by ECV desc; everything else is in_plan = False.
"""
from __future__ import annotations

import datetime as dt
import os

import numpy as np
import pandas as pd

from .scorer import VisitScorer, band_for   # noqa: F401

EARLY_BUCKETS = {"current", "30-Jan", "0-30", "1-30", "31-60", "61-89"}

# Confidence-aware routing (our differentiator): match the plan's precision to the DATA's precision.
# A minute-level optimised sequence is only honest when the position is tight; at post-office /
# pincode uncertainty the right instruction is "get to this locality, then confirm the door". The
# uncertainty column (geo_uncertainty_km) is carried from the book; the overview plan ignores it.
UNC_TIGHT_KM = float(os.environ.get("MODEL4_UNC_TIGHT_KM", "2.0"))   # rooftop / street level
UNC_LOOSE_KM = float(os.environ.get("MODEL4_UNC_LOOSE_KM", "8.0"))   # beyond this, locality-approx

STOP_COLS = ["run_id", "customer_id", "case_id", "customer_name", "mobile", "address",
             "territory", "collector_id", "collector_source", "plan_date", "cluster_id",
             "cluster_rank", "stop_sequence", "in_plan", "recovery_probability", "band",
             "lane", "amount_base", "expected_recovery", "ecv", "dpd_bucket", "state",
             "district", "pin", "post_office", "best_lat", "best_lon", "geo_level",
             "coord_source", "geo_uncertainty_km", "plan_confidence", "sequence_quality",
             "route_leg_min", "eta_min", "last_disposition", "last_visit_date",
             "next_step", "skip_reason", "model_version", "scored_at"]

SERVICE_MIN = 15.0        # minutes a collector spends at each doorstep (for arrival-time estimates)


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _lane(bucket: str) -> str:
    return "early" if str(bucket).strip() in EARLY_BUCKETS else "npa"


def build_plans(source: pd.DataFrame, scorer: VisitScorer, plan_date=None,
                max_doors=14, max_clusters=2, min_cluster_ecv=0.0, route=False) -> pd.DataFrame:
    df = source.copy().reset_index(drop=True)
    plan_date = plan_date or dt.date.today().isoformat()
    now = dt.datetime.now(dt.timezone.utc).isoformat()

    # 1. eligibility
    if "visit_eligible" in df.columns:
        df = df[_num(df["visit_eligible"]).fillna(0) == 1].copy().reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=STOP_COLS)
    geo = df.get("geo_level", pd.Series("none", index=df.index)).astype(str)
    routable = geo != "none"

    # 1b. coordinates: prefer a rooftop point (from the flywheel) over the pincode centroid
    roof_lat = _num(df["check_in_lat"]) if "check_in_lat" in df.columns else (
        _num(df["rooftop_lat"]) if "rooftop_lat" in df.columns else None)
    roof_lon = _num(df["check_in_lon"]) if "check_in_lon" in df.columns else (
        _num(df["rooftop_lon"]) if "rooftop_lon" in df.columns else None)
    cen_lat, cen_lon = _num(df.get("best_lat")), _num(df.get("best_lon"))
    if roof_lat is not None and roof_lon is not None:
        has_roof = roof_lat.notna() & roof_lon.notna()
        use_lat = roof_lat.where(has_roof, cen_lat)
        use_lon = roof_lon.where(has_roof, cen_lon)
        coord_source = np.where(has_roof.values, "rooftop", "centroid")
    else:
        use_lat, use_lon = cen_lat, cen_lon
        coord_source = np.array(["centroid"] * len(df))

    # 2. recovery score
    sc = scorer.score(df)
    p = sc["recovery_probability"].values

    # 3. two-lane ECV
    bucket = df.get("dpd_bucket_est", pd.Series("", index=df.index)).astype(str)
    lane = bucket.map(_lane)
    emi = _num(df.get("emi_total")).fillna(0)
    arr = _num(df.get("arrears_est")).fillna(0)
    amount_base = np.where(lane.values == "early", emi.values, arr.values)
    # if the lane's base is missing/zero, fall back to the other so a case is never zeroed out
    amount_base = np.where(amount_base > 0, amount_base,
                           np.where(lane.values == "early", arr.values, emi.values))
    ecv = p * amount_base

    # operational fields the collector needs to actually reach the door (name, phone, address text).
    # the full address_raw ("S/o ..., village, landmark, district, state") helps find the house; the
    # pincode only gives the locality centre-point. address text is NOT used for scoring - it is
    # carried through for the collector / supervisor screen.
    addr = df.get("address_raw")
    if addr is None or addr.isna().all():
        addr = df.get("address_free_text")
    out = pd.DataFrame({
        "customer_id": df.get("customer_id"),
        "case_id": df.get("customer_account_no"),
        "customer_name": df.get("customer_name"),
        "mobile": df.get("mobile"),
        "address": addr,
        "state": df.get("state"), "district": df.get("district"), "pin": df.get("pin"),
        "post_office": df.get("post_office"),
        "best_lat": use_lat.values, "best_lon": use_lon.values, "coord_source": coord_source,
        "geo_level": geo, "dpd_bucket": bucket,
        "recovery_probability": np.round(p, 6), "band": sc["band"].values,
        "next_step": sc["next_step"].values, "lane": lane.values,
        "amount_base": np.round(amount_base, 2), "expected_recovery": np.round(ecv, 2),
        "ecv": np.round(ecv, 2), "model_version": scorer.version, "scored_at": now,
        "plan_date": plan_date,
        "geo_uncertainty_km": (np.round(_num(df["geo_uncertainty_km"]), 2).values
                               if "geo_uncertainty_km" in df.columns else np.nan),
        "last_disposition": df.get("last_disposition"),
        "last_visit_date": df.get("last_visit_date"),
    })

    # collector allocation (real, from field-visit history): a collector's day = the customers
    # assigned to them. territory = the collector when we know one, else the geographic proxy
    # (state|district|pin). This replaces the pure-geography territory with the real owner.
    geo_terr = (out["state"].astype(str) + "|" + out["district"].astype(str)
                + "|" + out["pin"].astype(str))
    coll = df.get("collector_id")
    if coll is not None:
        out["collector_id"] = coll.values
        csrc = df.get("collector_source")
        out["collector_source"] = csrc.values if csrc is not None else None
        out["territory"] = [("collector:" + str(c).split(".")[0])
                            if pd.notna(c) and str(c) not in ("nan", "None", "") else g
                            for c, g in zip(coll.tolist(), geo_terr.tolist())]
    else:
        out["collector_id"] = None
        out["collector_source"] = None
        out["territory"] = geo_terr
    cl = df.get("geo_cluster")
    cluster_id = (cl.astype(str) if cl is not None else pd.Series(np.nan, index=out.index))
    cluster_id = cluster_id.where(cluster_id.notna() & (cluster_id != "nan"),
                                  out["post_office"].astype(str))
    cluster_id = cluster_id.where(cluster_id.notna() & (cluster_id != "nan"), out["pin"].astype(str))
    out["cluster_id"] = out["territory"] + "::" + cluster_id.astype(str)

    # Model-2 link (as in the overview plan): a customer with an OPEN promise-to-pay is NOT visited
    # before the promised date - give them until then. Lapsed promises stay in the plan (they said
    # they'd pay and didn't). ptp_hold = promise date still in the future vs the plan date.
    _lp = df.get("last_ptp_date")
    ptp = (pd.to_datetime(_lp, errors="coerce") if _lp is not None
           else pd.Series(pd.NaT, index=df.index))
    plan_ts = pd.Timestamp(plan_date)
    ptp_hold = (ptp.notna() & (ptp > plan_ts)).values
    ptp_date = ptp.dt.date.astype(str).values

    # Visit-outcome rules (Madhav parity): if the serving feed carries the last visit disposition,
    # route terminal / bad-address cases OUT of tomorrow's plan (verify instead of visit). No-op when
    # the column is absent - dispositions live in customer_tags today; wire that column in to activate.
    hold_reason = np.array([None] * len(out), dtype=object)
    hold_reason[ptp_hold] = ["open promise to pay until %s - do not visit before" % d
                             for d in ptp_date[ptp_hold]]
    disp = df.get("last_disposition")
    disp_hold = np.zeros(len(out), dtype=bool)
    if disp is not None:
        dn = disp.astype(str).str.upper().str.replace(r"[\s\-]+", "_", regex=True)
        paid = dn.isin(["ALREADY_PAID", "RECOVERED", "PAID"]).values
        badaddr = dn.isin(["MOVED", "RELOCATED", "WRONG_NUMBER", "NON_CONTACTABLE",
                           "ADDRESS_NOT_FOUND"]).values
        disp_hold = paid | badaddr
        hold_reason[paid] = "last visit: already paid - verify, do not re-visit"
        hold_reason[badaddr] = "last visit: moved / wrong address - send for verification"

    out["_hold"] = ptp_hold | disp_hold
    out["_hold_reason"] = hold_reason
    out["_routable"] = routable.values & ~out["_hold"].values

    # 4. cluster score with door-density boost
    same_addr = (_num(df["customers_at_same_address"]).fillna(1).values
                 if "customers_at_same_address" in df.columns else np.ones(len(df)))
    out["_same_addr"] = same_addr
    grp = out.groupby("cluster_id")
    cl_ecv = grp["ecv"].transform("sum")
    cl_n = grp["ecv"].transform("size")
    cl_sameaddr = grp["_same_addr"].transform("max")
    density_boost = 1.0 + np.minimum(0.5, 0.05 * (cl_n - 1)) + np.where(cl_sameaddr > 1, 0.1, 0.0)
    out["cluster_score"] = cl_ecv * density_boost

    # 5. pack per territory
    out["in_plan"] = False
    out["cluster_rank"] = np.nan
    out["stop_sequence"] = np.nan
    out["route_leg_min"] = np.nan
    out["eta_min"] = np.nan
    out["skip_reason"] = out["_routable"].map(
        lambda r: None if r else "no usable location (call-only)")
    # PTP / visit-outcome holds get a clearer reason than "no location"
    for i in out.index[out["_hold"].values]:
        out.at[i, "skip_reason"] = out.at[i, "_hold_reason"]

    if route:
        _route_pack(out, max_doors)                       # v2: OR-Tools travel-optimal sequence
    else:
        _cluster_pack(out, max_doors, max_clusters, min_cluster_ecv)   # v1: cluster-first

    # confidence-aware labelling: declare, per stop, how much the sequence can be trusted given the
    # position's uncertainty. Tight -> the optimised order is real; loose -> go to the locality and
    # confirm the door. This is the honest difference from a plan that prints a precise time for
    # every stop regardless of a 12 km position error.
    unc = _num(out["geo_uncertainty_km"])
    out["plan_confidence"] = np.where(unc.isna(), "Unknown",
                                      np.where(unc <= UNC_TIGHT_KM, "High",
                                               np.where(unc <= UNC_LOOSE_KM, "Medium", "Low")))
    inp_mask = out["in_plan"].values
    if route:
        seq_q = np.where(unc.values <= UNC_LOOSE_KM, "road-optimised", "locality-approx")
    else:
        seq_q = np.full(len(out), "cluster-order", dtype=object)
    out["sequence_quality"] = np.where(inp_mask, seq_q, None)

    # arrival-time estimate per stop (Madhav's "arrival time for each stop"): cumulative travel +
    # 15 min service at each prior door, minutes from the start of the collector's shift. Routed only.
    if route:
        for terr, tdf in out[out["in_plan"] == True].groupby("territory"):   # noqa: E712
            seq = tdf.sort_values("stop_sequence")
            legs = _num(seq["route_leg_min"]).fillna(0).values
            cum = 0.0
            for k, idx in enumerate(seq.index):
                cum += legs[k] + (SERVICE_MIN if k > 0 else 0.0)
                out.at[idx, "eta_min"] = int(round(cum))

    out = out.drop(columns=["_routable", "_same_addr", "cluster_score", "_hold", "_hold_reason"])
    out["run_id"] = None
    return out[[c for c in STOP_COLS if c in out.columns]]


def _cluster_pack(out, max_doors, max_clusters, min_cluster_ecv):
    """v1: rank clusters by ECV, take the top clusters up to the door cap, order by ECV."""
    for terr, tdf in out.groupby("territory"):
        rt = tdf[tdf["_routable"]]
        if rt.empty:
            continue
        cl_order = (rt.groupby("cluster_id")["cluster_score"].first().sort_values(ascending=False))
        cl_order = cl_order[cl_order >= min_cluster_ecv]
        doors_left = max_doors
        for rank, cid in enumerate(cl_order.index[:max_clusters], start=1):
            if doors_left <= 0:
                break
            cases = rt[rt["cluster_id"] == cid].sort_values("ecv", ascending=False)
            take = cases.index[:doors_left]
            for seq, idx in enumerate(take, start=1):
                out.at[idx, "in_plan"] = True
                out.at[idx, "cluster_rank"] = rank
                out.at[idx, "stop_sequence"] = seq
            doors_left -= len(take)


def _route_pack(out, max_doors, candidate_cap=30):
    """v2: per territory, take the top-ECV candidates with coordinates and let OR-Tools pick the
    subset (<= max_doors) that fits the day and minimises travel. Sets the routed sequence + legs."""
    from .routing import optimise_route, travel_time_matrix
    for terr, tdf in out.groupby("territory"):
        rt = tdf[tdf["_routable"] & tdf["best_lat"].notna() & tdf["best_lon"].notna()]
        if rt.empty:
            continue
        cand = rt.sort_values("ecv", ascending=False).head(candidate_cap)
        idxs = list(cand.index)
        coords = [(float(out.at[i, "best_lat"]), float(out.at[i, "best_lon"])) for i in idxs]
        prize = [float(out.at[i, "ecv"]) for i in idxs]
        res = optimise_route(coords, prize, max_stops=max_doors)
        order = res["order"]
        if not order:
            continue
        depot = res.get("depot")
        pts = [depot] + [coords[o] for o in order]
        M = travel_time_matrix(pts)
        for seq, o in enumerate(order, start=1):
            gi = idxs[o]
            out.at[gi, "in_plan"] = True
            out.at[gi, "cluster_rank"] = 1
            out.at[gi, "stop_sequence"] = seq
            out.at[gi, "route_leg_min"] = int(M[seq - 1, seq])   # minutes from previous stop


def plan_summary(stops: pd.DataFrame) -> dict:
    if stops is None or stops.empty:
        return {"territories": 0, "cases": 0, "in_plan": 0}
    inp = stops[stops["in_plan"] == True]  # noqa: E712
    out = {
        "territories": int(stops["territory"].nunique()),
        "clusters": int(stops["cluster_id"].nunique()),
        "cases_scored": int(len(stops)),
        "cases_in_plan": int(len(inp)),
        "planned_expected_recovery": round(float(inp["expected_recovery"].sum()), 2),
        "by_band": {b: int((stops["band"] == b).sum()) for b in ("High", "Medium", "Low")},
        "by_lane": {l: int((stops["lane"] == l).sum()) for l in ("early", "npa")},
    }
    if "coord_source" in stops.columns:
        out["rooftop_coords"] = int((inp["coord_source"] == "rooftop").sum())
    if "route_leg_min" in stops.columns and inp["route_leg_min"].notna().any():
        out["routed"] = True
        out["total_travel_min"] = int(inp["route_leg_min"].fillna(0).sum())
    # confidence-aware routing: how much of the plan is a trustworthy door sequence vs locality-level
    if "sequence_quality" in stops.columns:
        sq = inp["sequence_quality"].fillna("")
        out["sequence_quality"] = {
            "road_optimised": int((sq == "road-optimised").sum()),
            "locality_approx": int((sq == "locality-approx").sum()),
            "cluster_order": int((sq == "cluster-order").sum()),
        }
    if "plan_confidence" in stops.columns:
        out["by_confidence"] = {c: int((inp["plan_confidence"] == c).sum())
                                for c in ("High", "Medium", "Low", "Unknown")}
    return out
