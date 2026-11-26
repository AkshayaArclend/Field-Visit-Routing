# Model 4 demo — run sheet (Field-Visit Routing & Allocation, F19)

Runs on the local file store. No database, nothing external. One command.

## Start it
```bash
cd "A_Field_Visit\field_visit_service"
python demo\start_demo.py
```
Or double-click **`demo\run_demo.bat`**. It builds a run if needed, then starts the API on
**http://localhost:8111**. Ready when you see `Uvicorn running on http://0.0.0.0:8111`.

## Three ways to show output
- **Browser:** `/docs`, `/ai/visit-plans/summary`, `/ai/visit-plans/worklist?limit=20`
- **Postman:** import `demo\Model4-FieldVisit.postman_collection.json` (`base` already
  `http://localhost:8111`), run folders top to bottom.
- **Swagger `/docs`:** every endpoint has a Try-it-out button.

## The story (5 min)
1. **"We planned every eligible case last night."** `/ai/visit-plans/summary` — total cases,
   split by band (High/Medium/Low), planned expected recovery, and the confidence mix
   (road-optimised vs locality-approx stops).
2. **"Here's who to visit, most money-at-stake first."** `/ai/visit-plans/worklist?limit=20` —
   highest-ECV in-plan cases on top, each with band, lane and expected recovery.
3. **"A collector's actual day."** `GET /ai/visit-plans/me?territory=Bihar|Saran|841301` — the
   ordered stops with sequence, ECV, and `sequence_quality` telling the collector which stops are
   door-exact vs "find the locality, confirm the door".
4. **"Per case: the recommendation."** `GET /ai/visit-plans/cases/{id}` — recovery probability,
   band, lane, ECV, next step.
5. **"Real-time scoring."** Folder 5 — `POST /ai/visit-plans/predict` with a raw case body:
   recovery probability + band, two-lane ECV, SHAP reasons, and `sequenceTrust`.
6. **"Production-shaped."** `/ai/visit-plans/runs/live` — every plan tied to a dated run + model
   version; re-scoring swaps the live run atomically.

## How we beat the overview plan
`GET /ai/models/visit` shows the card. Two things their plan does not have:
- **A real recovery model** — we predict P(a visit recovers), validated on real `customer_tags`
  outcomes (point-in-time **AUC 0.854**, High band ~88% real recovery). Their plan values a visit
  by Model-1 exposure only.
- **Confidence-aware routing** — we match the plan's precision to the position's uncertainty
  (`sequence_quality`); their plan prints an exact time for every stop at ±12 km error.

## Stop
`Ctrl + C`. Troubleshooting: `demo\cleanup_ports.ps1` frees stray servers on 8111-8130.
