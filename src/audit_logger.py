"""Append-only structured Privacy & Data Lineage Audit Logger (Module 3 — Sprint 1)."""
import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return SHA-256 hex digest of a file for immutable lineage tracking."""
    if not path.exists() or not path.is_file():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


class PrivacyAuditLogger:
    """Records RBAC actor, pipeline stage, SHA-256 lineage, and PII controls to JSONL."""

    def __init__(self, log_path: Optional[Path] = None, actor_role: str = "data_engineer_pipeline"):
        repo_root = Path(__file__).resolve().parents[1]
        self.log_path = Path(log_path) if log_path else (repo_root / "logs" / "privacy_audit.jsonl")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.actor_role = os.environ.get("PIPELINE_ACTOR_ROLE", actor_role)
        self.run_id = datetime.now(timezone.utc).strftime("m3_run_%Y%m%dT%H%M%SZ")

        self._logger = logging.getLogger("privacy_audit")
        self._logger.setLevel(logging.INFO)
        if not self._logger.handlers:
            stream = logging.StreamHandler()
            stream.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            self._logger.addHandler(stream)

    def log_event(
        self,
        stage: str,
        action: str,
        input_rows: Optional[int] = None,
        output_rows: Optional[int] = None,
        pii_columns_dropped: Optional[list] = None,
        source_path: Optional[Path] = None,
        target_path: Optional[Path] = None,
        status: str = "SUCCESS",
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        event: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "actor_role": self.actor_role,
            "stage": stage,
            "action": action,
            "status": status,
            "input_rows": input_rows,
            "output_rows": output_rows,
            "pii_columns_dropped": pii_columns_dropped or [],
            "source_artifact": str(source_path.name) if source_path else None,
            "source_sha256": sha256_file(source_path)[:16] if source_path else None,
            "target_artifact": str(target_path.name) if target_path else None,
            "target_sha256": sha256_file(target_path)[:16] if target_path else None,
            "details": details or {},
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._logger.info(
            "stage=%s action=%s status=%s in=%s out=%s",
            stage, action, status, input_rows, output_rows,
        )
        return event
