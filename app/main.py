"""FastAPI Production Serving App for Instagram Virality Pre-Publish Scoring (Modules 4-6 / v3.0.0).

Includes:
  - /health, /model-info, /predict (Strict extra='forbid' Anti-Leakage Gate)
  - /explanations/recent & Explanation Store audit persistence (logs/explanation_store.jsonl)
  - /monitoring/summary & /metrics (Prometheus OpenMetrics endpoint for live scraping)
"""
import json
import os
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from explanation_store import ExplanationStore  # noqa: E402
from schemas import HealthResponse, ModelInfoResponse, ViralityPredictionRequest, ViralityPredictionResponse  # noqa: E402

METRICS_STATE: Dict[str, Any] = {
    "predict_requests_total": 0,
    "predict_flagged_mitigated_total": 0,
    "leakage_or_validation_blocks_total": 0,
    "predict_latency_ms_sum": 0.0,
    "tier_requests": Counter(),
}


def _resolve_model_path() -> Path:
    env_p = os.environ.get("VIRALITY_MODEL_PATH")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    default_p = REPO_ROOT / "models" / "virality_champion_v1.joblib"
    if default_p.exists():
        return default_p
    local_p = APP_DIR.parent / "virality_champion_v1.joblib"
    if local_p.exists():
        return local_p
    raise FileNotFoundError(f"Champion bundle not found at {default_p}")


@lru_cache(maxsize=1)
def get_champion_bundle():
    return joblib.load(_resolve_model_path())


@lru_cache(maxsize=1)
def get_manifest() -> Dict[str, Any]:
    mf = REPO_ROOT / "models" / "model_manifest.json"
    if mf.exists():
        return json.loads(mf.read_text(encoding="utf-8"))
    return {}


def get_explanation_store() -> ExplanationStore:
    env_log = os.environ.get("EXPLANATION_STORE_PATH")
    return ExplanationStore(Path(env_log)) if env_log else ExplanationStore()


app = FastAPI(
    title="Instagram Pre-Publish Virality Scoring & Governance API (BAN6800 v3.0.0)",
    description=(
        "Human-in-the-loop pre-publish virality ranking, local TreeSHAP attribution, "
        "Equalized-Odds tier thresholding, counterfactual What-If guidance, audit Explanation Store, "
        "and Prometheus drift/fairness telemetry. Strictly enforces pre-publish inputs."
    ),
    version="3.0.0",
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    if request.url.path == "/predict":
        METRICS_STATE["leakage_or_validation_blocks_total"] += 1
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
def health_check() -> HealthResponse:
    try:
        bundle = get_champion_bundle()
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name="instagram-virality-champion",
            model_version=bundle.version,
            leakage_firewall="strict_prepublish_extra_forbid",
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model artifact unavailable: {exc}") from exc


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Governance"])
def model_info() -> ModelInfoResponse:
    bundle = get_champion_bundle()
    manifest = get_manifest()
    return ModelInfoResponse(
        model_name=manifest.get("model_name", "instagram-virality-champion"),
        model_version=bundle.version,
        cv_protocol="5-Fold GroupKFold (0 Author Overlap) + 2026 Forward Holdout",
        roc_auc_5fold=0.6885,
        pr_auc_5fold=0.3722,
        global_threshold=round(float(bundle.global_threshold), 4),
        tier_mitigated_thresholds=bundle.tier_thresholds,
        intended_use="Pre-publish advisory creative ranking for Nano/Micro accounts; advisory-only warnings on Macro/Mega.",
    )


@app.post("/predict", response_model=ViralityPredictionResponse, tags=["Inference"])
def predict_virality(request: ViralityPredictionRequest) -> ViralityPredictionResponse:
    t0 = time.perf_counter()
    bundle = get_champion_bundle()
    payload = request.model_dump()
    result = bundle.explain_and_recommend_single(payload, top_k=8)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    METRICS_STATE["predict_requests_total"] += 1
    METRICS_STATE["predict_latency_ms_sum"] += latency_ms
    METRICS_STATE["tier_requests"][result["creator_tier"]] += 1
    if result["decision_fairness_mitigated"]:
        METRICS_STATE["predict_flagged_mitigated_total"] += 1

    if os.environ.get("DISABLE_EXPLANATION_LOG", "0") != "1":
        get_explanation_store().log_prediction(
            payload=payload,
            prediction=result,
            source="fastapi_predict",
            latency_ms=latency_ms,
        )

    return ViralityPredictionResponse(**result)


@app.get("/explanations/recent", tags=["Explainability & Audit"])
def recent_explanations(limit: int = 20) -> Dict[str, Any]:
    store = get_explanation_store()
    return {
        "summary": store.summarize(),
        "records": store.read_recent(limit=min(max(limit, 1), 100)),
    }


@app.get("/monitoring/summary", tags=["Monitoring & Fairness"])
def monitoring_summary() -> Dict[str, Any]:
    mon_p = REPO_ROOT / "reports" / "monitoring_report.json"
    if not mon_p.exists():
        raise HTTPException(status_code=404, detail="Monitoring report not generated yet.")
    return json.loads(mon_p.read_text(encoding="utf-8"))


@app.get("/metrics", response_class=PlainTextResponse, tags=["Monitoring & Fairness"])
def prometheus_metrics() -> Response:
    mon_p = REPO_ROOT / "reports" / "monitoring_report.json"
    mon = json.loads(mon_p.read_text(encoding="utf-8")) if mon_p.exists() else {}
    perf = mon.get("performance_drift", {})
    cur = perf.get("current_2026", {})
    fair_cur = mon.get("fairness_drift", {}).get("current_2026", {}).get("mitigated_policy", {})

    lines: List[str] = [
        "# HELP virality_predict_requests_total Total valid pre-publish scoring requests served.",
        "# TYPE virality_predict_requests_total counter",
        f"virality_predict_requests_total {METRICS_STATE['predict_requests_total']}",
        "# HELP virality_leakage_blocks_total Total HTTP 422 leakage/schema violation blocks.",
        "# TYPE virality_leakage_blocks_total counter",
        f"virality_leakage_blocks_total {METRICS_STATE['leakage_or_validation_blocks_total']}",
        "# HELP virality_predict_latency_ms_sum Cumulative inference latency in milliseconds.",
        "# TYPE virality_predict_latency_ms_sum counter",
        f"virality_predict_latency_ms_sum {METRICS_STATE['predict_latency_ms_sum']:.2f}",
        "# HELP virality_monitoring_prediction_psi Prediction distribution PSI vs 2022-2025 baseline.",
        "# TYPE virality_monitoring_prediction_psi gauge",
        f"virality_monitoring_prediction_psi {float(perf.get('prediction_psi', 0.0)):.4f}",
        "# HELP virality_monitoring_current_roc_auc Current 2026 forward window ROC-AUC.",
        "# TYPE virality_monitoring_current_roc_auc gauge",
        f"virality_monitoring_current_roc_auc {float(cur.get('roc_auc', 0.0)):.4f}",
        "# HELP virality_monitoring_current_tpr_di Current 2026 Equal-Opportunity TPR Disparate Impact ratio.",
        "# TYPE virality_monitoring_current_tpr_di gauge",
        f"virality_monitoring_current_tpr_di {float(fair_cur.get('tpr_di_ratio', 0.0)):.4f}",
    ]
    for tier, count in sorted(METRICS_STATE["tier_requests"].items()):
        safe_t = tier.replace('"', "")
        lines.append(f'virality_predict_by_tier_total{{tier="{safe_t}"}} {count}')

    return Response(content="\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
