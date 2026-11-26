# Docker demo (Postman) — Model 4 visit-plan-service (F19)

Self-contained container serving the baked parquet run in `./data` — no database.

## Run it
```powershell
cd "A_Field_Visit\field_visit_service"
docker compose -f docker-compose.demo.yml up --build
```
When you see `Uvicorn running on http://0.0.0.0:8111`, it's ready.

## Use it in Postman
- Import `demo\Model4-FieldVisit.postman_collection.json` (variable `base` = `http://localhost:8111`)
- Run folders top to bottom.

Browser quick checks:
- http://localhost:8111/docs
- http://localhost:8111/ai/visit-plans/summary — bands + planned recovery + confidence mix
- http://localhost:8111/ai/visit-plans/worklist?limit=20 — highest-ECV in-plan cases first

## Two modes
| File | Store | For |
|---|---|---|
| `docker-compose.demo.yml` (this) | parquet (baked run, offline) | the Postman demo |
| `docker-compose.ai.yml` | postgres (schema `ai_routing`) | the production platform |

Same image; only `MODEL4_STORE`/DSN env differs. To point the container at local Postgres,
set `MODEL4_STORE=postgres` and
`MODEL4_PG_DSN=postgresql://ai_reader:ai_reader_local@host.docker.internal:5433/ai_scoring`
with `MODEL4_PG_SCHEMA=ai_routing`.
