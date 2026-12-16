"""Audit Explanation Store (Final Project Governance Layer):
Persists privacy-safe TreeSHAP drivers, counterfactual scenarios, fairness thresholds,
and request hashes to an append-only JSONL ledger (logs/explanation_store.jsonl).
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORE_PATH = REPO_ROOT / "logs" / "explanation_store.jsonl"


def _canonical_request_hash(payload: Dict[str, Any]) -> str:
    safe_copy = {
        k: v
        for k, v in payload.items()
        if k not in {"username", "full_name", "bio", "email", "phone", "location_name"}
    }
    blob = json.dumps(safe_copy, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class ExplanationStore:
    """Append-only explanation audit log with zero raw PII or client text storage."""

    def __init__(self, store_path: Optional[Path] = None):
        self.store_path = Path(store_path) if store_path else DEFAULT_STORE_PATH
        self.store_path.parent.mkdir(parents=True, exist_ok=True)

    def log_prediction(
        self,
        payload: Dict[str, Any],
        prediction: Dict[str, Any],
        source: str = "fastapi_predict",
        latency_ms: float = 0.0,
        case_tag: Optional[str] = None,
    ) -> Dict[str, Any]:
        ts = datetime.now(timezone.utc).isoformat()
        req_hash = _canonical_request_hash(payload)
        exp_seed = f"{ts}|{req_hash}|{source}"
        exp_id = "exp_" + hashlib.sha256(exp_seed.encode("utf-8")).hexdigest()[:12]

        drivers = [
            {
                "feature": d.get("feature"),
                "shap_log_odds": round(float(d.get("shap_log_odds", 0.0)), 4),
                "direction": d.get("direction", "positive"),
            }
            for d in prediction.get("top_local_treeshap_drivers", [])[:4]
        ]
        cfs = prediction.get("counterfactual_recommendations", [])
        top_cf = None
        if cfs:
            c0 = cfs[0]
            top_cf = {
                "action": c0.get("action"),
                "new_probability": round(float(c0.get("new_probability", 0.0)), 4),
                "delta_probability": round(float(c0.get("delta_probability", 0.0)), 4),
                "flips_to_viral": bool(c0.get("flips_to_viral", False)),
            }

        entry: Dict[str, Any] = {
            "explanation_id": exp_id,
            "timestamp_utc": ts,
            "source": source,
            "case_tag": case_tag,
            "request_sha256": req_hash,
            "model_version": prediction.get("model_version", "v1.0.0"),
            "creator_tier": prediction.get("creator_tier", payload.get("creator_tier", "Unknown")),
            "media_type_label": payload.get("media_type_label"),
            "sentimental_goal": payload.get("sentimental_goal"),
            "language": payload.get("language", "unknown"),
            "has_text_overlay": bool(payload.get("has_text_overlay", False)),
            "viral_probability": round(float(prediction.get("viral_probability", 0.0)), 4),
            "predicted_engagement_lift": round(float(prediction.get("predicted_engagement_lift", 0.0)), 4),
            "global_threshold": round(float(prediction.get("global_threshold", 0.205)), 4),
            "decision_global": bool(prediction.get("decision_global", False)),
            "tier_mitigated_threshold": round(float(prediction.get("tier_mitigated_threshold", 0.205)), 4),
            "decision_fairness_mitigated": bool(prediction.get("decision_fairness_mitigated", False)),
            "top_treeshap_drivers": drivers,
            "top_counterfactual": top_cf,
            "latency_ms": round(float(latency_ms), 2),
        }

        with self.store_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=True) + "\n")
        return entry

    def read_recent(self, limit: int = 25) -> List[Dict[str, Any]]:
        if not self.store_path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        for line in self.store_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                continue
        return rows[-max(1, limit):][::-1]

    def summarize(self) -> Dict[str, Any]:
        if not self.store_path.exists():
            return {
                "total_records": 0,
                "positive_rate_mitigated": 0.0,
                "avg_latency_ms": 0.0,
                "by_tier": {},
            }
        rows = self.read_recent(limit=5000)
        n = len(rows)
        if n == 0:
            return {"total_records": 0, "positive_rate_mitigated": 0.0, "avg_latency_ms": 0.0, "by_tier": {}}
        by_tier: Dict[str, int] = {}
        for r in rows:
            t = str(r.get("creator_tier", "Unknown"))
            by_tier[t] = by_tier.get(t, 0) + 1
        pos_rate = sum(1 for r in rows if r.get("decision_fairness_mitigated")) / n
        latencies = [float(r.get("latency_ms", 0.0)) for r in rows]
        return {
            "total_records": n,
            "positive_rate_mitigated": round(pos_rate, 4),
            "avg_latency_ms": round(sum(latencies) / n, 2),
            "by_tier": by_tier,
        }
