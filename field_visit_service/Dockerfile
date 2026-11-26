FROM python:3.11-slim

WORKDIR /app

# libgomp needed by catboost / lightgbm / xgboost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY field_visit ./field_visit
COPY api ./api
COPY jobs ./jobs
COPY geo ./geo
COPY finalised_models_v1 ./finalised_models_v1
COPY sample_data ./sample_data
# serving-time enrichment joins + the pre-built real-visit / point-in-time feeds (keyed by customer_id)
COPY real_labels/build_enrichment.py real_labels/build_pit_serving.py ./real_labels/
COPY training_data/field_visit_enrichment.parquet training_data/field_visit_pit_features.parquet ./training_data/

ENV MODEL4_PORT=8111
EXPOSE 8111

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8111/health').status==200 else 1)"

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8111"]
