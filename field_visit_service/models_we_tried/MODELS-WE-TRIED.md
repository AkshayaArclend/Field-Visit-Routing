# Model 4 (F19) — models we tried

We did not ship the first learner that worked. Seven candidates were trained on the same
splits and the same label and compared on the test split; the pipeline is in
`research/` (`fv_features.py`, `fv_bakeoff.py`, `fv_finalize.py`) and the raw numbers in
`bakeoff_results.json`.

## The label — two synthetic regimes (read this first)

The Feature-19 attributes review is explicit: **there is no field-visit table and no visit
outcome anywhere in Collections yet.** So there is nothing real to train on. We used two synthetic
regimes, in order:

1. **Snapshot-derived label (deprecated).** A domain-grounded label built directly from the
   snapshot features (`fv_features.make_recovery_label`). It worked, but training a model on a
   label derived from the same features is partly **circular** — the 0.78 AUC measured fit to our
   own rule, not recovery.
2. **Simulated field-visit log (current).** `synthetic/generate_visits.py` simulates ~90 days of
   the collector app running: each eligible borrower gets a visit event (doorstep GPS, disposition,
   amount) via a causal process — *was the borrower found → met → what disposition → did a payment
   land within 30 days*. The label `paid_after_visit` therefore depends on borrower features **and**
   visit execution **and** noise, with an achievable-but-imperfect ceiling. This is the right
   structure, and it is what the real `field_visits` table will look like — swap the source and the
   pipeline is unchanged. It also yields **rooftop coordinates** (one unique point per borrower).

Both are synthetic. The bake-off below is on regime 2 (base rate ≈ 0.41).

## Bake-off on the simulated visit label (test split, n = 1,257)

| Model | AUC | PR-AUC | Brier | Top-decile lift |
|---|---|---|---|---|
| **catboost (challenger)** | **0.6311** | **0.5185** | 0.2376 | 1.37 |
| ensemble (catboost+xgboost) | 0.6276 | 0.5165 | 0.2345 | 1.35 |
| random_forest | 0.6235 | 0.5084 | 0.2321 | 1.31 |
| logreg (scorecard baseline) | 0.6231 | 0.5059 | 0.2322 | 1.22 |
| xgboost | 0.6202 | 0.5085 | 0.2334 | 1.35 |
| lightgbm | 0.6048 | 0.4893 | 0.2347 | 1.24 |
| hist_gbm | 0.6047 | 0.4912 | 0.2343 | 1.29 |

AUC ≈ 0.63 and top-decile lift ≈ 1.4 are **realistic, modest numbers** for a collections visit-
recovery model — predicting whether a visit recovers money is genuinely hard, because execution
(did you find them, were they home) matters as much as credit behaviour. On this more honest label
**CatBoost now wins on AUC *and* PR-AUC**, not just calibration.

## Why CatBoost for the challenger

On the visit label CatBoost is the clear top row on both AUC (0.6311) and PR-AUC (0.5185), handles
the categoricals natively, and keeps Model 4 consistent with Models 2 & 3. Calibration checked
(raw best: Brier raw 0.2301 < Platt 0.2308 < iso 0.2367) → ships raw probabilities. Top features:
days_since_last_payment, geo_uncertainty_km, dpd_est_max, cibil_score, dpd_bucket_est.

## What a trained RF/XGB would add later

Nothing material at this noise ceiling. The real upgrade is not a different learner — it is the
**real label** from the flywheel. Once that exists, re-run `fv_bakeoff.py` unchanged; the winner
may change, and that is the point of keeping the bake-off in the repo.

## Decision: ship the transparent scorecard as v1, keep CatBoost as the challenger

The bake-off is real, but it is against a **synthetic label**, so a 0.78 AUC measures fit to our
own rule, not real-world recovery — it is partly circular. Shipping a trained model on that basis
would overclaim. So:

- **Live v1 = a transparent rule-based scorecard** (`field_visit/scorecard.py`): an explicit
  weighting of the same drivers (recency 0.30, promise 0.22, DPD-freshness 0.16, principal-vs-
  penalty 0.14, bureau capacity 0.12, CIBIL 0.06) → recovery propensity (0–1) → ECV. It makes no
  predictive claim it can't back up, needs no label, and every case shows its per-signal
  contribution. Bands are set from the score distribution (~20% High / ~30% Medium / ~50% Low).
- **Challenger = CatBoost** (`finalised_models_v1/visit_recovery_score/`), reachable with
  `MODEL4_SCORER=catboost`. It stays ready so that, the moment the flywheel logs **real**
  outcomes, we retrain it, re-run this bake-off on the real label, and promote whichever genuinely
  beats the scorecard on real data.

The pipeline (ECV, clustering, API, explain) is **scorer-agnostic** — swapping scorers changes one
config value.

## CatBoost challenger artefacts

`finalised_models_v1/visit_recovery_score/recovery_catboost_v1.cbm` (+ `meta.json`).
Trained on train+valid of the simulated visit log, raw probabilities, bands High ≥ 0.45 /
Medium ≥ 0.25 / Low < 0.25. On the test label the bands separate monotonically
(High 52% recovery / Medium 33% / Low 25%). Regenerate everything with:
`python synthetic/generate_visits.py` then `python -I models_we_tried/research/fv_bakeoff.py
training_data/field_visits_synthetic.parquet` and `fv_finalize.py` on the same file.
