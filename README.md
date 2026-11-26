# A_Field_Visit — Model 4 (Feature 19)

**AI-Optimised Field-Visit Routing & Allocation.** Ranks delinquent cases by Expected
Collectible Value (ECV) and packs them into cluster-based day-plans per collector.

- **Service & code:** [`field_visit_service/`](field_visit_service/) — see its
  [README](field_visit_service/README.md).
- **Approach (end-to-end design):** `Model4-Field-Visit-Routing-Approach.docx` (in Downloads).
- **Model bake-off:** [`field_visit_service/models_we_tried/`](field_visit_service/models_we_tried/) —
  7 learners compared; **CatBoost** shipped (best PR-AUC + calibration; AUC within noise of the field).

## Status

End-to-end built and tested (service on **:8111**, 6/6 tests pass). Two halves:
1. **Recovery score (ML):** CatBoost → P(a visit recovers money), High/Medium/Low band.
2. **ECV + day-plan (OR):** two-lane ECV (early = emi×p, NPA = arrears×p) → cluster-first allocation.

## ⚠️ Interim proxy label

No real field-visit outcome exists in Collections yet (confirmed by
`Development_Research/Feature19_.../Feature19-Attributes.xlsx`: "visit outcome … must be built").
The model is trained on a **domain-grounded synthetic recovery label** — same pattern as Model 3
on synthetic data. The pipeline is label-agnostic: once the collector app logs doorstep GPS
(rooftop pins) + dispositions (the flywheel), swap in the real label and re-run the bake-off,
and the road-level VRP (Valhalla / OR-Tools) v2 upgrade unlocks.

## Data

Built on `field_visit_customers` (6,993 borrowers; 6,283 visit-eligible), the processed export
derived from the raw `Phase-1_2` core-banking dump.
