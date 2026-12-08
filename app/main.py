"""FastAPI Production Serving App for Instagram Virality Pre-Publish Scoring (Module 4 — Sprint 2)."""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
from fastapi import FastAPI, HTTPException

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from schemas import HealthResponse, ModelInfoResponse, ViralityPredictionRequest, ViralityPredictionResponse  # noqa: E402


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


app = FastAPI(
    title="Instagram Pre-Publish Virality Scoring API (BAN6800 v1.0.0)",
    description=(
        "Human-in-the-loop pre-publish virality ranking, local TreeSHAP attribution, "
        "Equalized-Odds tier thresholding, and counterfactual guidance. Strictly enforces pre-publish inputs."
    ),
    version="1.0.0",
)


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
    bundle = get_champion_bundle()
    result = bundle.explain_and_recommend_single(request.model_dump(), top_k=8)
    return ViralityPredictionResponse(**result)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
