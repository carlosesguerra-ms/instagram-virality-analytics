"""Final Project Unit & Integration Tests:
Covers ExplanationStore (zero-PII JSONL audit persistence), Drift & Fairness Monitoring,
Automated Retraining Trigger Evaluation, FastAPI /metrics + /explanations/recent endpoints,
Dashboard Tab 5 loaders, and Governance documentation artifacts.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("DISABLE_EXPLANATION_LOG", "1")

from fastapi.testclient import TestClient  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "app"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from dashboard_helpers import (  # noqa: E402
    PRESET_CASES,
    load_champion_bundle,
    load_monitoring_and_store,
    score_validated_payload,
)
from explanation_store import ExplanationStore  # noqa: E402
from main import app  # noqa: E402
from monitoring import DEFAULT_MONITOR_JSON, generate_monitoring_report  # noqa: E402
from retrain_pipeline import evaluate_retrain_triggers  # noqa: E402


class TestFinalProjectMonitoringAndGovernance(unittest.TestCase):
    def test_explanation_store_persists_zero_pii_records(self):
        bundle = load_champion_bundle()
        payload = next(v["payload"] for k, v in PRESET_CASES.items() if k.startswith("Case A"))
        pred = score_validated_payload(bundle, payload, top_k=5, record_explanation=False)

        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "exp.jsonl"
            store = ExplanationStore(store_path)
            entry = store.log_prediction(payload=payload, prediction=pred, source="unit_test", latency_ms=12.34)
            self.assertRegex(entry["explanation_id"], r"^exp_[0-9a-f]{12}$")
            self.assertRegex(entry["request_sha256"], r"^[0-9a-f]{16}$")
            raw_text = store_path.read_text(encoding="utf-8")
            self.assertNotIn("viaggiare in Cina", raw_text)
            self.assertEqual(store.summarize()["total_records"], 1)
            self.assertEqual(len(store.read_recent(limit=5)), 1)

    def test_monitoring_report_contract_and_retrain_triggers(self):
        rep = generate_monitoring_report(write_outputs=False) if DEFAULT_MONITOR_JSON.exists() else {}
        self.assertIn("performance_drift", rep)
        self.assertIn("fairness_drift", rep)
        self.assertGreater(rep["performance_drift"]["reference_2022_2025"]["n"], 3000)
        self.assertGreater(rep["performance_drift"]["current_2026"]["n"], 2000)
        trig = evaluate_retrain_triggers(rep)
        self.assertTrue(trig["triggered"])
        self.assertGreaterEqual(trig["trigger_count"], 2)

    def test_fastapi_monitoring_metrics_and_explanations_endpoints(self):
        client = TestClient(app)
        m_resp = client.get("/metrics")
        self.assertEqual(m_resp.status_code, 200)
        self.assertIn("virality_monitoring_current_roc_auc", m_resp.text)
        self.assertIn("virality_leakage_blocks_total", m_resp.text)

        mon_resp = client.get("/monitoring/summary")
        self.assertEqual(mon_resp.status_code, 200)
        self.assertIn("overall_status", mon_resp.json())

        exp_resp = client.get("/explanations/recent?limit=5")
        self.assertEqual(exp_resp.status_code, 200)
        self.assertGreaterEqual(len(exp_resp.json()["records"]), 1)

    def test_dashboard_monitoring_helper_and_governance_docs(self):
        mon, ret, store_sum, recent = load_monitoring_and_store(limit=10)
        self.assertTrue(mon)
        self.assertTrue(ret)
        self.assertGreaterEqual(store_sum["total_records"], 3)
        self.assertGreaterEqual(len(recent), 3)

        required_docs = [
            "ethical_ai_framework.md",
            "algorithmic_impact_assessment.md",
            "regulatory_compliance_report.md",
            "incident_and_decommissioning_plan.md",
            "public_trust_statement.md",
        ]
        for fname in required_docs:
            fpath = REPO_ROOT / "docs" / fname
            self.assertTrue(fpath.exists(), f"Missing required governance doc: {fname}")


if __name__ == "__main__":
    unittest.main()
