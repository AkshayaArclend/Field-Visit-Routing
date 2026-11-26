# visit-plan-service — Model 4 (F19, AI-Optimised Field-Visit Routing & Allocation)

Ranks delinquent cases by **Expected Collectible Value (ECV)** and packs them into
cluster-based **day-plans** per collector. Built on the `field_visit_customers` export
(6,993 borrowers; 6,283 visit-eligible). Same shape as the Model 1/2/3 services.

> **Approach:** targeting-first, cluster-based allocation. At today's centroid-level
> coordinates, clustering *is* the routing — no Valhalla/OR-Tools in v1. The scoring model and
> the day-plan API are the product; true road-level VRP is a v2 upgrade earned once the collector
> app logs doorstep GPS (rooftop pins) and dispositions (the real label). Full rationale:
> `Model4-Field-Visit-Routing-Approach.docx`.

## The two halves

1. **Recovery score** → `P(a visit recovers money)`, in a High/Medium/Low band. **Two scorers:**
   - **`scorecard` (default, the honest v1)** — a transparent weighted scorecard
     (`field_visit/scorecard.py`): recency 0.30, promise 0.22, DPD-freshness 0.16, principal-vs-
     penalty 0.14, bureau capacity 0.12, CIBIL 0.06. No training, no label, nothing to overclaim;
     every case shows its per-signal contribution.
   - **`catboost` (challenger)** — the trained model from the 7-model bake-off
     (`models_we_tried/`), set `MODEL4_SCORER=catboost`. Kept ready to promote once a **real**
     label exists.
2. **ECV + day-plan (operations research)** — two lanes pick the amount base, then cases are
   clustered by locality and packed into per-collector routes:
   - `ECV = recovery_probability × amount_base`
   - early lane (0–89 DPD): `amount_base = emi_total` (cure value)
   - NPA lane (90+ DPD): `amount_base = arrears_est` (overdue recoverable)

> ⚠️ **Why the scorecard is the default, not the model.** There is no real field-visit outcome in
> Collections yet (see `Development_Research/Feature19_.../Feature19-Attributes.xlsx`: "visit
> outcome … must be built"). Training a supervised model needs that outcome; training on a
> synthetic label makes it re-learn that label (circular). So v1 ships the transparent scorecard —
> it makes no predictive claim it can't back up — and the CatBoost challenger waits for the real
> label from the flywheel. Everything downstream (ECV, clustering, API) is scorer-agnostic.

## Run it (no DB, parquet)

```bash
cd field_visit_service
pip install -r requirements.txt

# 1. build a live day-plan run from the export
MODEL4_SOURCE_PATH="training_data/field_visit_customers.parquet" python -m jobs.nightly_scoring

# 2. serve
python -m uvicorn api.main:app --host 0.0.0.0 --port 8111
```

Health: `curl http://127.0.0.1:8111/health`

## Endpoints (`/ai/visit-plans`)

| Method | Path | What |
|---|---|---|
| GET | `/me?territory=&date=` | the collector's ordered day-plan |
| GET | `/?collectorId=&date=` | supervisor view of one collector/territory |
| POST | `/{plan}/skips` | log skipped stops (+ reason) |
| GET | `/worklist?band=&limit=` | highest-ECV in-plan cases first |
| GET | `/cases/{case_id}` | one case's recommendation |
| POST | `/cases/bulk` | up to N case ids |
| GET | `/summary` | counts by band + planned expected recovery |
| GET | `/runs/live` | which run is served |
| GET | `/raw` | raw full plan-stop records |
| POST | `/predict` | live recovery prediction, rich response |
| GET | `/ai/models/visit` | model card |
| GET | `/health` `/ready` `/config` | ops |

`collectorId`/`territory` is the `state|district|pin` key; the collector→territory mapping is
external (Collections owns agent geographies).

### Live prediction example

```bash
curl -X POST http://127.0.0.1:8111/ai/visit-plans/predict -H "Content-Type: application/json" -d '{
  "customer_id":"TEST-1","case_id":"CN-DEMO-001","as_of":"2026-11-15",
  "inputs":{"dpd_bucket_est":"31-60","dpd_est_max":45,"days_since_last_payment":20,
    "emi_total":8500,"arrears_est":17000,"promise_kept_rate":0.5,"cibil_score":640,
    "state":"Bihar","geo_level":"pin","geo_uncertainty_km":3}}'
```

Returns recovery probability + score, band, the two-lane ECV, SHAP reasons & drivers, case /
location context, band ladder, compared-to-typical, and a what-if block. Any omitted feature is
filled from a typical eligible case.

## Postgres (consolidated ai_scoring)

```bash
psql -d ai_scoring -f sql/001_ai_schema.sql    # visit_plans + visit_plan_stops + live view
MODEL4_STORE=postgres MODEL4_PG_DSN="postgresql://ai_model:...@host:5433/ai_scoring" \
  MODEL4_SOURCE=postgres MODEL4_REPLICA_DSN="postgresql://ai_reader:...@host:5433/ai_scoring" \
  python -m jobs.nightly_scoring
# API reads with the read-only ai_reader DSN
MODEL4_STORE=postgres MODEL4_PG_DSN="postgresql://ai_reader:...@host:5433/ai_scoring" \
  python -m uvicorn api.main:app --port 8111
```

Model 4 shares `scoring_runs`/`model_versions` with Models 1–3, distinguished by the
`model = 'field_visit'` lane (one live run per model).

## Layout

```
field_visit/      config · scorer · planner · store · explain · typical_case.json
api/main.py       FastAPI visit-plan-service (:8111)
jobs/             nightly_scoring.py (build plans + promote live)
models_we_tried/  MODELS-WE-TRIED.md + research/ (fv_features, fv_bakeoff, fv_finalize)
finalised_models_v1/visit_recovery_score/  recovery_catboost_v1.cbm + meta.json
sql/001_ai_schema.sql · tests/ · requirements.txt · Dockerfile · docker-compose.ai.yml
```

## v2 — rooftop routing (OR-Tools), now live

Once rooftop coordinates exist (from the flywheel / synthetic stand-in), the planner does **real
route optimisation** instead of cluster-first:

- `field_visit/routing.py` — two-wheeler travel-time matrix (Haversine stand-in for Valhalla; set
  `MODEL4_VALHALLA_URL` for real road times) + **OR-Tools prize-collecting TSP** (nearest-neighbour
  + 2-opt for the many small territories; OR-Tools for larger ones; safe fallback).
- `MODEL4_ROUTE=auto` (default) turns routing on automatically when rooftop coords are present,
  else v1 cluster-first. Each stop stores `route_leg_min` (travel from the previous stop).
- **Impact** (`synthetic/evaluate_routing.py`, on synthetic outcomes): **−44.5% collector travel**
  vs register order; targeting top-decile lift 1.28× for recovery (rank by probability). See
  `Model4-v2-Routing-and-Impact.docx`.

## Synthetic field-visit data (dummy — stands in for the flywheel)

No real visit data exists, so `synthetic/generate_visits.py` simulates ~90 days of the collector
app running (doorstep GPS + dispositions + payments). It produces a proper visit-outcome label
(`recovered`) and **rooftop coordinates** (one unique point per borrower), so the CatBoost
challenger can be trained/validated end-to-end and v2 routing can be demonstrated. See
`synthetic/README.md`. It is dummy data — point the pipeline at the real `field_visits` table when
it exists and nothing else changes.

## Scorers

- **Live v1 = scorecard** (`GET /ai/models/visit` shows `scorer_kind: scorecard`). Transparent,
  no training, no selection bias. **Validated on REAL outcomes: AUC 0.700, top-decile lift 2.35×.**
- **Challenger = CatBoost, now trained on REAL field-visit outcomes** (`MODEL4_SCORER=catboost`).
  Real label from the bridged `customer_tags` export (1,166 visited customers, 22.4% recovery),
  leakage-safe features. **5-fold CV: AUC 0.768 / PR-AUC 0.519 / top-decile lift 2.73×; bands
  separate 49% → 28% → 8% real recovery (6×).** The earlier synthetic model is retained as
  `recovery_catboost_synth_v1.cbm`. Full detail + promotion path: `finalised_models_v1/
  visit_recovery_score/MODEL-CARD.md`. Retrain: `python -m real_labels.finalize_real_model`.

### Real-label pipeline (`real_labels/`)
The tag export → recovery label → join → retrain path is built and run:
`build_labels.py` (label table), `eval_real_label.py` (honest metrics, leakage check),
`finalize_real_model.py` (train + calibrate + save). See `real_labels/README.md`.

## Location & routing precision (`geo/`)

Coordinates today are **post-office / pincode centroids** (~2,043 distinct points for 6,993
customers) — fine for pincode-cluster routing (v1), not for door-level ordering. `geo/geocode.py`
is a **privacy-preserving** refiner (strips PII, no address leaves the machine) with a pluggable
backend:
- **Production path:** set `MODEL4_GEOCODER_URL` to a self-hosted Nominatim/Photon (OSM, data stays
  in India) for real street-level geocoding.
- **Offline GeoNames fallback:** measured and **not enabled by default** — on this book it tends to
  snap to district-town centres and *reduces* coordinate diversity, so it does not reliably improve
  precision. Real door-level precision needs the street geocoder above, or app-captured GPS.
