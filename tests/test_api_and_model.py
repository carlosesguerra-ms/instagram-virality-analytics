"""Module 4 Unit & FastAPI Serving Integration Tests (unittest & pytest compatible)."""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("DISABLE_EXPLANATION_LOG", "1")
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "app"))

from features_modeling import BLACKLIST_COLS, COVERT_LEAKAGE_COLS, build_single_request_features
from main import app


class TestModule4ModelAndAPI(unittest.TestCase):
    def test_single_request_features_leakage_clean(self):
        df, ts = build_single_request_features({
            "media_type_label": "Carousel",
            "caption": "5 hidden gem tips to visit this week! Which one is your favorite?",
            "hashtags": ["travel", "coffee"],
            "image_description": "Clean infographic carousel cover with bold headline text.",
            "has_text_overlay": True,
            "is_professional": False,
            "quality_score": 7.5,
            "sentimental_goal": "Informational_Guide",
        })
        self.assertEqual(len(df), 1)
        self.assertFalse(set(df.columns).intersection(BLACKLIST_COLS))
        self.assertFalse(set(df.columns).intersection(COVERT_LEAKAGE_COLS))
        self.assertEqual(float(df.loc[0, "cap_cta_comment"]), 1.0)
        self.assertEqual(float(df.loc[0, "cap_guide_listicle"]), 1.0)
        self.assertEqual(len(ts["caption"]), 1)

    def test_fastapi_health_and_model_info(self):
        model_file = REPO_ROOT / "models" / "virality_champion_v1.joblib"
        if not model_file.exists():
            self.skipTest("Serialized model not yet generated.")
        client = TestClient(app)
        h = client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertTrue(h.json()["model_loaded"])

        mi = client.get("/model-info")
        self.assertEqual(mi.status_code, 200)
        self.assertEqual(mi.json()["model_version"], "v1.0.0")
        self.assertIn("Nano (<10K)", mi.json()["tier_mitigated_thresholds"])

    def test_fastapi_predict_and_counterfactuals(self):
        model_file = REPO_ROOT / "models" / "virality_champion_v1.joblib"
        if not model_file.exists():
            self.skipTest("Serialized model not yet generated.")
        client = TestClient(app)
        payload = {
            "media_type_label": "Video/Reel",
            "caption": "Morning walk by the coast",
            "hashtags": ["morning", "ocean"],
            "image_description": "Scenic sunlit coastline video frame with soft waves",
            "has_text_overlay": True,
            "is_professional": True,
            "quality_score": 8.0,
            "sentimental_goal": "Aesthetic_Aspirational",
            "image_category": "landscape",
            "creator_tier": "Mega (1M+)",
        }
        resp = client.post("/predict", json=payload)
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertGreaterEqual(body["viral_probability"], 0.0)
        self.assertLessEqual(body["viral_probability"], 1.0)
        self.assertIn("Exogenous", body["tier_reliability_warning"])
        self.assertGreater(len(body["top_local_treeshap_drivers"]), 0)
        self.assertGreater(len(body["counterfactual_recommendations"]), 0)

    def test_fastapi_rejects_post_publish_leakage_payload(self):
        client = TestClient(app)
        bad_payload = {
            "media_type_label": "Photo",
            "caption": "Test post",
            "image_description": "Simple landscape frame",
            "likes": 50000,
        }
        resp = client.post("/predict", json=bad_payload)
        self.assertEqual(resp.status_code, 422)

    def test_sensitivity_report_is_strictly_oof_not_insample(self):
        import json
        xr = REPO_ROOT / "reports" / "xai_and_sensitivity_report.json"
        if not xr.exists():
            self.skipTest("XAI report not yet generated.")
        data = json.loads(xr.read_text(encoding="utf-8"))
        base_auc = data["sensitivity_noise_stress_test"][0]["roc_auc"]
        self.assertLess(base_auc, 0.76, "Baseline stress-test AUC must reflect strict out-of-fold evaluation, not in-sample fit.")

    def test_spline_fallback_matches_native_m1_pre(self):
        import joblib
        import numpy as np
        import pandas as pd

        model_file = REPO_ROOT / "models" / "virality_champion_v1.joblib"
        if not model_file.exists():
            self.skipTest("Serialized model not yet generated.")
        bundle = joblib.load(model_file)
        df, ts = build_single_request_features({
            "media_type_label": "Carousel",
            "caption": "Top 5 places to see in autumn with commentary",
            "hashtags": ["travel", "autumn"],
            "image_description": "Scenic travel guide cover with text overlay",
            "has_text_overlay": True,
            "is_professional": True,
            "quality_score": 8.0,
            "sentimental_goal": "Informational_Guide",
        })
        mm = bundle.mm_extractor.transform(ts, include_novelty=True)
        X_full = pd.concat([df.reset_index(drop=True), mm.reset_index(drop=True)], axis=1)
        z_native = bundle.m1["pre"].transform(X_full)
        if hasattr(z_native, "toarray"):
            z_native = z_native.toarray()
        z_fallback = bundle._safe_transform_m1_fallback(X_full)
        self.assertEqual(z_native.shape, z_fallback.shape)
        self.assertLess(float(np.max(np.abs(z_native - z_fallback))), 1e-12)


if __name__ == "__main__":
    unittest.main()
