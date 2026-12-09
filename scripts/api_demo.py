"""BAN6800 Module 5 API Demo Script: Demonstrates Module 4 FastAPI /health, /model-info,
valid /predict draft scoring + What-If comparison, and HTTP 422 Anti-Leakage rejection.

Usage:
  python scripts/api_demo.py --inprocess
  python scripts/api_demo.py --url http://127.0.0.1:8000
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(APP_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dashboard_helpers import PRESET_CASES, humanize_feature_name, neutralize_counterfactual_label  # noqa: E402


def run_api_demo(base_url: str | None = None, inprocess: bool = True) -> Dict[str, Any]:
    if inprocess or not base_url:
        from fastapi.testclient import TestClient
        from main import app

        client = TestClient(app)
        mode_label = "FastAPI TestClient (In-Process)"

        def _get(path: str):
            return client.get(path)

        def _post(path: str, payload: Dict[str, Any]):
            return client.post(path, json=payload)
    else:
        import httpx

        base = base_url.rstrip("/")
        mode_label = f"Live HTTP Server ({base})"

        def _get(path: str):
            return httpx.get(f"{base}{path}", timeout=15.0)

        def _post(path: str, payload: Dict[str, Any]):
            return httpx.post(f"{base}{path}", json=payload, timeout=15.0)

    print("=" * 72)
    print(f"BAN6800 API DEMO  |  Mode: {mode_label}")
    print("=" * 72)

    r_health = _get("/health")
    assert r_health.status_code == 200, r_health.text
    health = r_health.json()
    print(f"[1/4] GET /health      -> {r_health.status_code} | model={health['model_name']} ({health['model_version']}) | firewall={health['leakage_firewall']}")

    r_info = _get("/model-info")
    assert r_info.status_code == 200, r_info.text
    info = r_info.json()
    print(f"[2/4] GET /model-info  -> {r_info.status_code} | 5-Fold ROC-AUC={info['roc_auc_5fold']} | PR-AUC={info['pr_auc_5fold']} | Tiers={len(info['tier_mitigated_thresholds'])}")

    case_a_key = next(k for k in PRESET_CASES if k.startswith("Case A"))
    case_c_key = next(k for k in PRESET_CASES if k.startswith("Case C"))

    p_a = PRESET_CASES[case_a_key]["payload"]
    r_a = _post("/predict", p_a)
    assert r_a.status_code == 200, r_a.text
    res_a = r_a.json()
    top_drv_a = res_a["top_local_treeshap_drivers"][0]
    print(
        f"[3a/4] POST /predict (Case A Carousel) -> prob={res_a['viral_probability']*100:.2f}% "
        f"(tier cutoff={res_a['tier_mitigated_threshold']*100:.2f}%, mitigated_flag={res_a['decision_fairness_mitigated']}) "
        f"| Top driver: {humanize_feature_name(top_drv_a['feature'])} ({top_drv_a['shap_log_odds']:+.3f})"
    )

    p_c = PRESET_CASES[case_c_key]["payload"]
    r_c = _post("/predict", p_c)
    assert r_c.status_code == 200, r_c.text
    res_c = r_c.json()
    first_cf = res_c["counterfactual_recommendations"][0]
    print(
        f"[3b/4] POST /predict (Case C Scenery Reel) -> prob={res_c['viral_probability']*100:.2f}% "
        f"| Top What-If: {neutralize_counterfactual_label(first_cf['action'])} -> "
        f"{first_cf['new_probability']*100:.2f}% ({first_cf['delta_probability']*100:+.2f} pp)"
    )

    leak_payload = {
        "media_type_label": "Photo",
        "caption": "Draft visual with illegal post-publish leak field",
        "image_description": "Clean visual card",
        "likes": 50000,
    }
    r_leak = _post("/predict", leak_payload)
    assert r_leak.status_code == 422, f"Expected 422 rejection, got {r_leak.status_code}"
    print(f"[4/4] POST /predict (Leakage Attack 'likes=50000') -> HTTP {r_leak.status_code} BLOCKED (extra='forbid' active)")
    print("=" * 72)

    return {
        "mode": mode_label,
        "health": health,
        "model_info": info,
        "case_a_prediction": res_a,
        "case_c_prediction": res_c,
        "leakage_rejection_status": r_leak.status_code,
    }


def main():
    parser = argparse.ArgumentParser(description="Demonstrate the BAN6800 Instagram Virality FastAPI service.")
    parser.add_argument("--url", default=None, help="Running FastAPI base URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--inprocess", action="store_true", help="Run against in-process FastAPI TestClient")
    parser.add_argument("--save-json", default=None, help="Optional path to save demo response artifact")
    args = parser.parse_args()

    out = run_api_demo(base_url=args.url, inprocess=args.inprocess or (args.url is None))
    if args.save_json:
        Path(args.save_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved JSON demo output -> {args.save_json}")


if __name__ == "__main__":
    main()
