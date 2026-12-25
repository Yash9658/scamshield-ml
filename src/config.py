"""Configuration loader backed by YAML and environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML config and apply safe environment variable overrides."""
    path = Path(config_path or os.environ.get("SCAMSHIELD_CONFIG", DEFAULT_CONFIG_PATH))
    with path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    artifacts = cfg.setdefault("artifacts", {})
    if os.environ.get("ARTIFACT_SOURCE"):
        artifacts["source"] = os.environ["ARTIFACT_SOURCE"].strip().lower()
    if os.environ.get("ARTIFACTS_DIR"):
        artifacts["local_dir"] = os.environ["ARTIFACTS_DIR"].strip()
    if os.environ.get("S3_BUCKET"):
        artifacts["s3_bucket"] = os.environ["S3_BUCKET"].strip()
    if os.environ.get("S3_PREFIX"):
        artifacts["s3_prefix"] = os.environ["S3_PREFIX"].strip()
    if os.environ.get("HF_REPO_ID"):
        artifacts["hf_repo_id"] = os.environ["HF_REPO_ID"].strip()
    if os.environ.get("HF_REVISION"):
        artifacts["hf_revision"] = os.environ["HF_REVISION"].strip()

    genai = cfg.setdefault("genai", {})
    if "GENAI_ENABLED" in os.environ:
        genai["enabled"] = os.environ["GENAI_ENABLED"].strip().lower() in ("1", "true", "yes")
    if os.environ.get("GEMINI_MODEL"):
        genai["model"] = os.environ["GEMINI_MODEL"].strip()

    api = cfg.setdefault("api", {})
    if "REQUIRE_API_KEY" in os.environ:
        api["require_api_key"] = os.environ["REQUIRE_API_KEY"].strip().lower() in (
            "1",
            "true",
            "yes",
        )
    if os.environ.get("CORS_ORIGINS"):
        api["cors_origins"] = [
            origin.strip() for origin in os.environ["CORS_ORIGINS"].split(",") if origin.strip()
        ]

    return cfg
