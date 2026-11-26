# Synthetic field-visit data (dummy — stands in for the flywheel)

There is no real field-visit data in Collections yet. `generate_visits.py` simulates ~90 days of
the collector app already running, so Model 4 can be trained, validated and demonstrated
end-to-end. **This is dummy data.** The moment the real `field_visits` table exists, point the
pipeline at it — nothing else changes.

## Generate

```bash
python synthetic/generate_visits.py
```

Writes to `training_data/`:

| File | What |
|---|---|
| `field_visits_synthetic.parquet` | one visit event per eligible borrower + all borrower columns + the `recovered` label |
| `address_points_synthetic.parquet` | rooftop coordinates per `customer_id` (what the GPS flywheel would capture) |

## How it is built (causal, not a lookup)

For each eligible borrower a visit is simulated as: **found premises? → met borrower? →
disposition → payment within 30 days.**

- **Rooftop coordinates** — the pincode centroid jittered within its uncertainty to a believable
  door location (+ a GPS accuracy in metres). Result: 6,283 **unique** points vs ~1,968 shared
  centroids before.
- **found / met** — driven by address quality (pin validity, geo uncertainty) and borrower
  engagement (recent payers are more reachable). Base rates ~89% found, ~76% met.
- **disposition** — Paid / Part-Paid / PTP / Refused (if met, driven by a pay-propensity `q` built
  from recency, promise-keeping, principal-vs-penalty, bureau capacity, CIBIL, DPD) or Premises-
  Locked / Not-Found / Wrong-Address (if not met).
- **`recovered` (label)** — `paid_after_visit`: 1 if a meaningful payment lands within 30 days.
  Depends on borrower features **and** visit execution **and** noise → a realistic, imperfectly-
  predictable target (base rate ≈ 0.41).

## Visit-record columns (the Field-Visit Logging Spec schema)

`visit_id, customer_id, case_id, collector_id, check_in_ts, check_in_lat, check_in_lon,
gps_accuracy_m, disposition, amount_collected, payment_mode, visit_dwell_min, met_borrower,
found_premises, recovered` — plus every original borrower column.

## What it unlocks

- A **proper training label** (`recovered`) that is visit-outcome-driven, not snapshot-circular —
  the CatBoost challenger (`finalised_models_v1`) is trained on it (AUC ≈ 0.63, realistic).
- **Rooftop coordinates** so the v2 road-level routing (OR-Tools + Valhalla) can be demonstrated.

Deterministic: fixed seed, so re-running reproduces the same data.
