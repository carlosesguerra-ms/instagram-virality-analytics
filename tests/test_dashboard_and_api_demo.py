"""Module 5 Unit Tests for Dashboard Helpers, Fairlearn Audit, Presets & API Demo."""
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "app"))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from api_demo import run_api_demo  # noqa: E402
from dashboard_helpers import (  # noqa: E402
    PRESET_CASES,
    compute_fairlearn_tier_audit,
    humanize_feature_name,
    load_champion_bundle,
    load_reports,
    neutralize_counterfactual_label,
    score_validated_payload,
)
from schemas import ViralityPredictionRequest  # noqa: E402


class TestModule5DashboardAndDemo(unittest.TestCase):
    def test_presets_strictly_pass_pydantic_schema(self):
        for name, meta in PRESET_CASES.items():
            req = ViralityPredictionRequest(**meta["payload"])
            self.assertEqual(req.media_type_label, meta["payload"]["media_type_label"], name)

    def test_fairlearn_parity_matches_mitigated_contract(self):
        _, fair, _, _ = load_reports()
        pre = compute_fairlearn_tier_audit(fair, mode="global")
        post = compute_fairlearn_tier_audit(fair, mode="mitigated")
        self.assertFalse(pre["passes_four_fifths_tpr"])
        self.assertLess(pre["fairlearn_tpr_di_ratio"], 0.60)
        self.assertTrue(post["passes_four_fifths_tpr"])
        self.assertGreaterEqual(post["fairlearn_tpr_di_ratio"], 0.80)
        self.assertLess(post["fairlearn_fnr_gap_pp"], 11.0)

    def test_human_translation_and_neutral_counterfactuals(self):
        self.assertNotIn("fmt_x_goal", humanize_feature_name("fmt_x_goal_x_overlay"))
        lbl = neutralize_counterfactual_label("Joint Playbook: Carousel + Info Guide + Text Hook + Comment CTA")
        self.assertNotIn("recommend", lbl.lower())
        self.assertIn("Scenario", lbl)

    def test_live_bundle_scoring_and_whatif_delta(self):
        bundle = load_champion_bundle()
        case_c = next(v["payload"] for k, v in PRESET_CASES.items() if k.startswith("Case C"))
        base = score_validated_payload(bundle, case_c, top_k=6)
        mod = dict(case_c)
        mod["sentimental_goal"] = "Conversational_Hook"
        mod["has_text_overlay"] = False
        whatif = score_validated_payload(bundle, mod, top_k=6)
        self.assertGreater(whatif["viral_probability"], base["viral_probability"])

    def test_api_demo_runs_and_blocks_leakage(self):
        out = run_api_demo(inprocess=True)
        self.assertEqual(out["health"]["status"], "ok")
        self.assertEqual(out["leakage_rejection_status"], 422)


if __name__ == "__main__":
    unittest.main()
