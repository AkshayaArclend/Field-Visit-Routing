# -*- coding: utf-8 -*-
"""Where visit day-plans live. Parquet (local) and Postgres, behind one interface, with the run /
check / promote-live lifecycle used by Models 1-3. One row per eligible case per run (the plan
stop); the read path serves the live run. Postgres: Model 4 owns its schema `ai_routing` inside the
`ai_scoring` database (mirrors Model 3's `ai_contactability`), so its live-run switch never collides
with the other models. Source rows are read from the `replica_collections` read replica.
"""
from __future__ import annotations

import datetime as dt
import json
import os

import pandas as pd

from .planner import STOP_COLS

SCORE_COLS = STOP_COLS   # stored columns = the plan-stop columns


class ScoreStore:
    def start_run(self, model_version, note=""): raise NotImplementedError
    def write_scores(self, run_id, df): raise NotImplementedError
    def finish_run(self, run_id, status, row_count, checks=None): raise NotImplementedError
    def set_live(self, run_id): raise NotImplementedError
    def live_run(self): raise NotImplementedError
    def get_scores(self, ids, by="case_id", run_id=None): raise NotImplementedError
    def worklist(self, band=None, limit=50, run_id=None): raise NotImplementedError
    def summary(self, run_id=None): raise NotImplementedError


# --------------------------------------------------------------- parquet
class ParquetStore(ScoreStore):
    def __init__(self, root: str):
        self.root = root
        self.scores_dir = os.path.join(root, "scores")
        os.makedirs(self.scores_dir, exist_ok=True)
        self.runs_path = os.path.join(root, "runs.json")
        if not os.path.exists(self.runs_path):
            self._save({"next_id": 1, "runs": {}})

    def _load(self): return json.load(open(self.runs_path, encoding="utf-8"))

    def _save(self, d):
        tmp = self.runs_path + ".tmp"
        json.dump(d, open(tmp, "w", encoding="utf-8"), indent=1, default=str)
        os.replace(tmp, self.runs_path)

    def start_run(self, model_version, note=""):
        d = self._load(); rid = d["next_id"]; d["next_id"] = rid + 1
        d["runs"][str(rid)] = {"run_id": rid, "model_version": model_version, "note": note,
            "status": "RUNNING", "is_live": False, "row_count": 0,
            "started_at": dt.datetime.now(dt.timezone.utc).isoformat(), "finished_at": None, "checks": None}
        self._save(d); return rid

    def _p(self, rid): return os.path.join(self.scores_dir, "run_%d.parquet" % rid)

    def write_scores(self, run_id, df):
        df = df.copy(); df["run_id"] = run_id
        for c in SCORE_COLS:
            if c not in df.columns: df[c] = None
        df = df[SCORE_COLS]
        p = self._p(run_id)
        if os.path.exists(p):
            df = pd.concat([pd.read_parquet(p), df], ignore_index=True).drop_duplicates(
                subset=["run_id", "customer_id"], keep="last")
        df.to_parquet(p, index=False); return len(df)

    def finish_run(self, run_id, status, row_count, checks=None):
        d = self._load(); r = d["runs"][str(run_id)]
        r.update(status=status, row_count=int(row_count), checks=checks,
                 finished_at=dt.datetime.now(dt.timezone.utc).isoformat())
        self._save(d)

    def set_live(self, run_id):
        d = self._load()
        if d["runs"][str(run_id)]["status"] != "SUCCEEDED":
            raise RuntimeError("run %d not SUCCEEDED" % run_id)
        for r in d["runs"].values(): r["is_live"] = False
        d["runs"][str(run_id)]["is_live"] = True; self._save(d)

    def live_run(self):
        for r in self._load()["runs"].values():
            if r.get("is_live"): return r
        return None

    def _frame(self, run_id=None):
        if run_id is None:
            live = self.live_run()
            if live is None: return pd.DataFrame()
            run_id = live["run_id"]
        p = self._p(run_id)
        return pd.read_parquet(p) if os.path.exists(p) else pd.DataFrame()

    def get_scores(self, ids, by="case_id", run_id=None):
        df = self._frame(run_id)
        if df.empty: return []
        wanted = [str(i) for i in ids]
        hit = df[df[by].astype(str).isin(wanted)]
        return json.loads(hit.to_json(orient="records", date_format="iso"))

    def worklist(self, band=None, limit=50, run_id=None, in_plan_only=True):
        df = self._frame(run_id)
        if df.empty: return []
        if in_plan_only and "in_plan" in df.columns:
            df = df[df["in_plan"] == True]  # noqa: E712
        if band: df = df[df["band"] == band]
        df = df.sort_values("ecv", ascending=False).head(int(limit))   # best rupee recovery first
        return json.loads(df.to_json(orient="records", date_format="iso"))

    def plan_for(self, territory, plan_date=None, run_id=None):
        df = self._frame(run_id)
        if df.empty: return []
        df = df[(df["territory"] == territory) & (df["in_plan"] == True)]  # noqa: E712
        if plan_date: df = df[df["plan_date"] == plan_date]
        df = df.sort_values(["cluster_rank", "stop_sequence"])
        return json.loads(df.to_json(orient="records", date_format="iso"))

    def raw_all(self, limit=100, run_id=None):
        df = self._frame(run_id)
        if df.empty: return []
        if limit: df = df.head(int(limit))
        return json.loads(df.to_json(orient="records", date_format="iso"))

    def summary(self, run_id=None):
        df = self._frame(run_id)
        if df.empty: return {"total_cases": 0}
        live = self.live_run() or {}
        inp = df[df["in_plan"] == True] if "in_plan" in df.columns else df  # noqa: E712
        by_band = {b: int((df["band"] == b).sum()) for b in ("High", "Medium", "Low")}
        out = {"run_id": int(live.get("run_id", 0)), "model_version": live.get("model_version"),
               "total_cases": int(len(df)), "cases_in_plan": int(len(inp)),
               "territories": int(df["territory"].nunique()),
               "planned_expected_recovery": round(float(inp["expected_recovery"].sum()), 2),
               "by_band": by_band,
               "by_lane": {l: int((df["lane"] == l).sum()) for l in ("early", "npa")}}
        # confidence-aware routing: how much of the plan is a trustworthy door sequence
        if "sequence_quality" in inp.columns:
            sq = inp["sequence_quality"].fillna("")
            out["sequence_quality"] = {k: int((sq == k).sum())
                                       for k in ("road-optimised", "locality-approx", "cluster-order")}
        if "plan_confidence" in inp.columns:
            out["by_confidence"] = {c: int((inp["plan_confidence"] == c).sum())
                                    for c in ("High", "Medium", "Low", "Unknown")}
        return out


# --------------------------------------------------------------- postgres
class PostgresStore(ScoreStore):
    def __init__(self, dsn, schema="ai_routing"):
        import psycopg2
        self._pg = psycopg2; self.dsn = dsn; self.schema = schema
        self.model = "field_visit"   # this model's lane in the shared scoring_runs ledger

    def _conn(self): return self._pg.connect(self.dsn)

    def start_run(self, model_version, note=""):
        with self._conn() as c, c.cursor() as cur:
            cur.execute("insert into {s}.scoring_runs (model, model_version, note, status) "
                        "values (%s,%s,%s,'RUNNING') returning run_id".format(s=self.schema),
                        (self.model, model_version, note))
            return cur.fetchone()[0]

    def write_scores(self, run_id, df):
        from psycopg2.extras import execute_values
        import numpy as np
        df = df.copy(); df["run_id"] = run_id
        for c in SCORE_COLS:
            if c not in df.columns: df[c] = None
        safe = df[SCORE_COLS].astype(object).where(pd.notna(df[SCORE_COLS]), None)
        def nat(v):
            if isinstance(v, np.generic): return v.item()
            return v
        rows = [tuple(nat(v) for v in r) for r in safe.itertuples(index=False, name=None)]
        sql = ("insert into {s}.visit_plan_stops ({c}) values %s "
               "on conflict (run_id, customer_id) do update set " +
               ", ".join("%s=excluded.%s" % (k, k) for k in SCORE_COLS if k not in ("run_id", "customer_id"))
               ).format(s=self.schema, c=", ".join(SCORE_COLS))
        with self._conn() as c, c.cursor() as cur:
            execute_values(cur, sql, rows, page_size=10000)
        return len(df)

    def finish_run(self, run_id, status, row_count, checks=None):
        with self._conn() as c, c.cursor() as cur:
            cur.execute("update {s}.scoring_runs set status=%s,row_count=%s,checks=%s,finished_at=now() "
                        "where run_id=%s".format(s=self.schema),
                        (status, int(row_count), json.dumps(checks) if checks else None, run_id))

    def set_live(self, run_id):
        with self._conn() as c, c.cursor() as cur:
            cur.execute("select status from {s}.scoring_runs where run_id=%s".format(s=self.schema), (run_id,))
            r = cur.fetchone()
            if not r or r[0] != "SUCCEEDED": raise RuntimeError("run %s not SUCCEEDED" % run_id)
            cur.execute("update {s}.scoring_runs set is_live=false where is_live and model=%s"
                        .format(s=self.schema), (self.model,))
            cur.execute("update {s}.scoring_runs set is_live=true where run_id=%s".format(s=self.schema), (run_id,))

    def live_run(self):
        with self._conn() as c, c.cursor() as cur:
            cur.execute("select run_id,model_version,status,is_live,row_count,started_at,finished_at "
                        "from {s}.scoring_runs where is_live and model=%s".format(s=self.schema), (self.model,))
            r = cur.fetchone()
            if not r: return None
            k = ["run_id", "model_version", "status", "is_live", "row_count", "started_at", "finished_at"]
            return dict(zip(k, r))

    def _rows(self, cur):
        import datetime as _dt
        from decimal import Decimal
        def j(v):
            if isinstance(v, (_dt.date, _dt.datetime)): return v.isoformat()
            if isinstance(v, Decimal): return float(v)
            return v
        return [{k: j(v) for k, v in zip(SCORE_COLS, r)} for r in cur.fetchall()]

    def get_scores(self, ids, by="case_id", run_id=None):
        if by not in ("case_id", "customer_id", "territory"): raise ValueError(by)
        with self._conn() as c, c.cursor() as cur:
            cur.execute("select {c} from {s}.visit_plan_stops_live where {by}=any(%s)".format(
                c=", ".join(SCORE_COLS), s=self.schema, by=by), [[str(i) for i in ids]])
            return self._rows(cur)

    def worklist(self, band=None, limit=50, run_id=None, in_plan_only=True):
        where = ["in_plan = true"] if in_plan_only else []
        args = []
        if band: where.append("band = %s"); args.append(band)
        w = ("where " + " and ".join(where)) if where else ""
        args.append(int(limit))
        sql = ("select {c} from {s}.visit_plan_stops_live {w} order by ecv desc limit %s").format(
            c=", ".join(SCORE_COLS), s=self.schema, w=w)
        with self._conn() as c, c.cursor() as cur:
            cur.execute(sql, args); return self._rows(cur)

    def plan_for(self, territory, plan_date=None, run_id=None):
        args = [territory]
        extra = ""
        if plan_date: extra = "and plan_date = %s"; args.append(plan_date)
        sql = ("select {c} from {s}.visit_plan_stops_live where territory=%s and in_plan=true {e} "
               "order by cluster_rank, stop_sequence").format(c=", ".join(SCORE_COLS), s=self.schema, e=extra)
        with self._conn() as c, c.cursor() as cur:
            cur.execute(sql, args); return self._rows(cur)

    def raw_all(self, limit=100, run_id=None):
        sql = "select {c} from {s}.visit_plan_stops_live limit %s".format(
            c=", ".join(SCORE_COLS), s=self.schema)
        with self._conn() as c, c.cursor() as cur:
            cur.execute(sql, [int(limit)]); return self._rows(cur)

    def summary(self, run_id=None):
        with self._conn() as c, c.cursor() as cur:
            cur.execute("select count(*), count(*) filter (where in_plan), "
                        "count(distinct territory), coalesce(sum(expected_recovery) filter (where in_plan),0) "
                        "from {s}.visit_plan_stops_live".format(s=self.schema))
            total, inplan, terr, rec = cur.fetchone()
            cur.execute("select band,count(*) from {s}.visit_plan_stops_live group by band".format(s=self.schema))
            by_band = {b: int(n) for b, n in cur.fetchall()}
            cur.execute("select coalesce(sequence_quality,''),count(*) from {s}.visit_plan_stops_live "
                        "where in_plan group by 1".format(s=self.schema))
            seq = {k: int(n) for k, n in cur.fetchall()}
            cur.execute("select coalesce(plan_confidence,'Unknown'),count(*) from {s}.visit_plan_stops_live "
                        "where in_plan group by 1".format(s=self.schema))
            conf = {k: int(n) for k, n in cur.fetchall()}
            live = self.live_run() or {}
            return {"run_id": live.get("run_id"), "model_version": live.get("model_version"),
                    "total_cases": int(total), "cases_in_plan": int(inplan),
                    "territories": int(terr), "planned_expected_recovery": float(rec),
                    "by_band": by_band,
                    "sequence_quality": {k: seq.get(k, 0) for k in ("road-optimised", "locality-approx", "cluster-order")},
                    "by_confidence": {k: conf.get(k, 0) for k in ("High", "Medium", "Low", "Unknown")}}


def build_store(cfg) -> ScoreStore:
    if cfg.store_backend == "postgres":
        return PostgresStore(cfg.pg_dsn, cfg.pg_schema)
    return ParquetStore(cfg.store_root)
