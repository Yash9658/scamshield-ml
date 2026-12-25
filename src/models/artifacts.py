"""Pluggable model artifact loader supporting local disk, AWS S3, and pinned HF Hub."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def resolve_artifacts_dir(cfg: dict[str, Any]) -> Path:
    """Resolve and (when remote) download model artifacts to a local directory.

    Supports:
    - source='local': reads directly from `artifacts.local_dir`.
    - source='s3': downloads prefix `s3://{s3_bucket}/{s3_prefix}/` via boto3
      (uses EC2/ECS IAM role automatically when static keys are absent).
    - source='hf': downloads via huggingface_hub snapshot_download with pinned
      `hf_revision` when provided.
    """
    art_cfg = cfg["artifacts"]
    source = str(art_cfg.get("source", "local")).lower()
    local_dir = Path(art_cfg.get("local_dir", "artifacts"))

    if source == "local":
        return local_dir

    if source == "s3":
        bucket = art_cfg.get("s3_bucket", "")
        prefix = art_cfg.get("s3_prefix", "").strip("/")
        if not bucket:
            raise ValueError("ARTIFACT_SOURCE=s3 requires S3_BUCKET to be set.")
        import boto3

        local_dir.mkdir(parents=True, exist_ok=True)
        s3 = boto3.client("s3")
        paginator = s3.get_paginator("list_objects_v2")
        dl_prefix = f"{prefix}/" if prefix else ""
        count = 0
        for page in paginator.paginate(Bucket=bucket, Prefix=dl_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith("/"):
                    continue
                rel = key[len(dl_prefix) :] if dl_prefix else key
                dest = local_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, key, str(dest))
                count += 1
        logger.info("Downloaded %d artifact(s) from s3://%s/%s", count, bucket, prefix)
        return local_dir

    if source == "hf":
        repo_id = art_cfg.get("hf_repo_id", "")
        revision = art_cfg.get("hf_revision") or None
        if not repo_id:
            raise ValueError("ARTIFACT_SOURCE=hf requires HF_REPO_ID to be set.")
        if revision is None:
            logger.warning(
                "HF_REVISION is unpinned for %s; pin a commit SHA for reproducible deploys.",
                repo_id,
            )
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(local_dir),
        )
        return Path(path)

    raise ValueError(f"Unsupported artifacts.source={source!r}. Use 'local', 's3', or 'hf'.")
