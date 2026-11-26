# -*- coding: utf-8 -*-
"""Configuration for the visit-plan-service (Model 4, F19).

All from the environment so the same image runs everywhere. Defaults point at the local
artefacts + parquet so the service starts with no setup. Mirrors the Model 1/2/3 service config.
Service port 8111 matches the visit-plan-service in the AI system-design diagram.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # field_visit_service/
ROOT = os.path.dirname(HERE)                                         # A_Field_Visit/


def _b(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    # --- scorer: "scorecard" (honest rule-based v1, default) or "catboost" (challenger)
    scorer_kind: str = field(default_factory=lambda: os.environ.get("MODEL4_SCORER", "scorecard"))

    # --- model artefacts (used only by the catboost challenger)
    model_dir: str = field(default_factory=lambda: os.environ.get(
        "MODEL4_MODEL_DIR", os.path.join(HERE, "finalised_models_v1")))

    # --- store (plans). "parquet" today, "postgres" when the DB is connected
    store_backend: str = field(default_factory=lambda: os.environ.get("MODEL4_STORE", "parquet"))
    store_root: str = field(default_factory=lambda: os.environ.get(
        "MODEL4_STORE_ROOT", os.path.join(HERE, "data")))
    pg_dsn: str = field(default_factory=lambda: os.environ.get("MODEL4_PG_DSN", ""))
    pg_schema: str = field(default_factory=lambda: os.environ.get("MODEL4_PG_SCHEMA", "ai_routing"))

    # --- source (eligible cases + features). "parquet" is the export we test against.
    source_backend: str = field(default_factory=lambda: os.environ.get("MODEL4_SOURCE", "parquet"))
    source_path: str = field(default_factory=lambda: os.environ.get(
        "MODEL4_SOURCE_PATH", os.path.join(HERE, "sample_data", "field_visit_sample.parquet")))
    replica_dsn: str = field(default_factory=lambda: os.environ.get("MODEL4_REPLICA_DSN", ""))
    replica_schema: str = field(default_factory=lambda: os.environ.get("MODEL4_REPLICA_SCHEMA", "public"))
    replica_table: str = field(default_factory=lambda: os.environ.get("MODEL4_REPLICA_TABLE", "field_visit_customers"))

    # --- planner knobs
    # route_mode: "auto" (road-route when rooftop coords are present, else cluster-first),
    # "on" (always route), "off" (always cluster-first / v1)
    route_mode: str = field(default_factory=lambda: os.environ.get("MODEL4_ROUTE", "auto"))
    max_doors_per_collector: int = field(default_factory=lambda: int(os.environ.get("MODEL4_MAX_DOORS", "14")))
    min_doors_per_collector: int = field(default_factory=lambda: int(os.environ.get("MODEL4_MIN_DOORS", "8")))
    max_clusters_per_collector: int = field(default_factory=lambda: int(os.environ.get("MODEL4_MAX_CLUSTERS", "2")))
    min_cluster_ecv: float = field(default_factory=lambda: float(os.environ.get("MODEL4_MIN_CLUSTER_ECV", "0")))

    # --- external geo engines (run on another machine; empty = use offline fallbacks:
    #     haversine travel-times + the offline gazetteer. Fill with the other laptop's LAN IP.)
    valhalla_url: str = field(default_factory=lambda: os.environ.get("MODEL4_VALHALLA_URL", ""))
    geocoder_url: str = field(default_factory=lambda: os.environ.get("MODEL4_GEOCODER_URL", ""))
    landmark_geocode: bool = field(default_factory=lambda: _b("MODEL4_LANDMARK_GEOCODE", True))

    # --- service
    port: int = field(default_factory=lambda: int(os.environ.get("MODEL4_PORT", "8111")))
    base_path: str = field(default_factory=lambda: os.environ.get("MODEL4_BASE_PATH", "/ai/visit-plans"))
    models_path: str = field(default_factory=lambda: os.environ.get("MODEL4_MODELS_PATH", "/ai/models"))
    max_bulk_ids: int = field(default_factory=lambda: int(os.environ.get("MODEL4_MAX_BULK", "500")))
    stale_after_hours: int = field(default_factory=lambda: int(os.environ.get("MODEL4_STALE_HOURS", "30")))

    # --- nightly job
    auto_promote: bool = field(default_factory=lambda: _b("MODEL4_AUTO_PROMOTE", True))

    def describe(self) -> dict:
        return {"scorer_kind": self.scorer_kind, "model_dir": self.model_dir,
                "store_backend": self.store_backend, "source_backend": self.source_backend,
                "store_root": self.store_root if self.store_backend == "parquet" else None,
                "pg_schema": self.pg_schema if self.store_backend == "postgres" else None,
                "route_mode": self.route_mode,
                "max_doors_per_collector": self.max_doors_per_collector,
                "max_clusters_per_collector": self.max_clusters_per_collector,
                "base_path": self.base_path, "models_path": self.models_path,
                "max_bulk_ids": self.max_bulk_ids, "stale_after_hours": self.stale_after_hours,
                "valhalla_url": self.valhalla_url or None,
                "geocoder_url": self.geocoder_url or None,
                "landmark_geocode": self.landmark_geocode,
                "port": self.port}


CONFIG = Config()
