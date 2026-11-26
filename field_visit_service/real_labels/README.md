# real_labels — the REAL field-visit recovery label (Model 4)

Turns the live app's **`customer_tags`** export (source = `FIELD_VISIT`) into a clean,
loan-level, **join-ready** recovery label. This is the first real-data step for Model 4 — it
replaces the synthetic `recovered` proxy the model has trained on so far.

Everything here runs **without any external dependency** on the export already in hand
(`customer_tags_field_visit.xlsx`, 3,439 FIELD_VISIT tags, 3,017 loans, 62 collectors,
8 Jul – 13 Nov 2026).

## Files

| File | What |
|---|---|
| `build_labels.py` | Parse the export → apply the label spec → dedup to loan level → flag attribution → write the label table + analysis. |
| `join_real_label.py` | Attach the label to the borrower feature frame **via the loan→customer bridge**, then the existing `fv_finalize.py` retrains unchanged. `--smoke` proves the whole path runs today. |
| `field_visit_labels.parquet` | **Output.** Loan-level, join-ready: `loan_id, case_id, label, outcome_tag, sub_tag, overdue_at_tagging, collector_id, n_visits, visit_attributable, any_already_paid`. |
| `label_analysis.json` | **Output.** Tag counts, recovery rate, attribution, median overdue by outcome, sub-tag reasons, monthly trend. |

## The label spec

"Did a field visit recover money?" (loan-level outcome = the most recent visit's tag)

- **1 (recovered):** `ALREADY_PAID`
- **0 (not):** `NON_CONTACTED`, `EMI_UNPAID`, `REFUSE_TO_PAY`, `WRONG_NUMBER`, `CONTACTED`
- **excluded:** `PTP` (promise, future), `RAISE_DISPUTE` (debt validity), `VISITED` (vague)

Result: **2,775 trainable loans — 589 recovered / 2,186 not (21.2%)**, 242 excluded.
Edit `LABEL_MAP` in `build_labels.py` to change the mapping and re-run.

## The one dependency (data, not code)

`customer_tags` is keyed by the **app's `loan_id`** (range ~18–16,600), a different id space
from our core-banking **`customer_id`**. Direct join ≈ 0%. Bridge:

```
customer_tags.loan_id  →  app loan/case table → account_number ("VL…")
                       →  field_visit_customers.account_nos ("VL0000000149256")
                       →  customer_id  →  all borrower features
```

Ask the team for the cases/loans export with **`(loan_id, account_number)`** (minimum).
`join_real_label.py --smoke` already proved the join→label→train path works end to end, so:

```bash
# today — prove the plumbing (fabricated bridge, meaningless metrics):
python -m real_labels.join_real_label --smoke

# when the bridge arrives — the real retrain, two commands:
python -m real_labels.join_real_label --bridge bridge.csv
python models_we_tried/research/fv_finalize.py training_data/field_visit_customers_reallabel.parquet
```

## What the data already proves (see `Model4-Real-Label-Analysis-and-Readiness.docx`)

- **The label is real:** median overdue is ₹8.5k for `ALREADY_PAID` vs ₹42–47k for the
  non-payers — small balances get recovered, exactly as expected. Amount is predictive.
- **Reachability dominates:** 42% `NON_CONTACTED` — a big part of "not recovered" is "couldn't
  find them," which is what the geo-precision workstream fixes.
- **August was a bulk sweep** (2,465 loans, 13.6%) vs small high-recovery follow-up months —
  model with a campaign/time control, don't pool blindly.
- **Reasons come free** from the structured `sub_tag` (No Response, Emi Paid, Foreclosure…) —
  no ML tagger needed.

Still synthetic/pending: rooftop GPS (needs a separate `geo_location` export) for v2 routing.
