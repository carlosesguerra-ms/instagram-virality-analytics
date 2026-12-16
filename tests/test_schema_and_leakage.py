"""Module 3 Governance & Engineering Unit Tests (unittest & pytest compatible)."""
import sys
import unittest
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "gx"))

from anonymizer import DIRECT_PII_COLUMNS, anonymize_dataframe, hash_identifier, scrub_text_pii
from data_pipeline import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    PRE_PUBLISH_CORE_COLUMNS,
    assert_leakage_firewall,
    compute_loo_account_baselines,
    resolve_data_dir,
    stage2_deduplicate_carousels,
)
from run_validation_suite import run_validation_suite


class TestModule3PipelineAndGovernance(unittest.TestCase):
    def test_allowlist_and_forbidden_disjoint(self):
        overlap = PRE_PUBLISH_CORE_COLUMNS.intersection(FORBIDDEN_LEAKAGE_COLUMNS)
        self.assertFalse(overlap, f"Leakage boundary violated by: {overlap}")
        assert_leakage_firewall(PRE_PUBLISH_CORE_COLUMNS)
        with self.assertRaises(ValueError):
            assert_leakage_firewall(["word_count", "likes"])

    def test_sha256_anonymization_and_pii_drop(self):
        h1 = hash_identifier("creator_alpha")
        h2 = hash_identifier("creator_alpha")
        self.assertEqual(h1, h2)
        self.assertRegex(h1, r"^acct_[0-9a-f]{12}$")

        sample = pd.DataFrame({
            "username": ["creator_alpha"],
            "location_lat": [25.76],
            "location_lng": [-80.19],
            "caption_clean_filled": ["DM @brand or email test@example.com"],
        })
        anon, dropped = anonymize_dataframe(sample, redact_caption=True)
        for col in ("username", "location_lat", "location_lng"):
            self.assertIn(col, dropped)
            self.assertNotIn(col, anon.columns)
        self.assertEqual(anon.loc[0, "author_id_hash"], h1)
        self.assertEqual(scrub_text_pii("Hi @friend mail a@b.com"), "Hi @USER_HANDLE mail [REDACTED_EMAIL]")

    def test_carousel_dedup_keeps_vlm_row_per_base_code(self):
        df = pd.DataFrame({
            "code": ["ABC123_1", "ABC123_2", "XYZ999"],
            "username": ["u1", "u1", "u2"],
            "posted_at": ["2025-01-01", "2025-01-01", "2025-01-02"],
            "likes": [100, 100, 50],
            "comments_count": [10, 10, 5],
            "is_professional": [None, True, False],
            "mood": [None, "modern", "cozy"],
            "fashion_visual_style": [None, "minimal-clean", None],
            "caption_clean": ["slide1", "slide2", "single"],
        })
        dedup = stage2_deduplicate_carousels(df)
        self.assertEqual(len(dedup), 2)
        abc_row = dedup[dedup["base_code"] == "ABC123"].iloc[0]
        self.assertTrue(bool(abc_row["has_vlm"]))

    def test_loo_baseline_strictly_prevents_self_leakage(self):
        base = pd.DataFrame({
            "username": ["u1"] * 5,
            "likes": [10, 20, 30, 40, 50],
            "comments_count": [1, 2, 3, 4, 5],
            "views": [None] * 5,
        })
        perturbed = base.copy()
        perturbed.loc[0, "likes"] = 999999  # Alter only post 0
        r1 = compute_loo_account_baselines(base, min_posts=5)
        r2 = compute_loo_account_baselines(perturbed, min_posts=5)
        self.assertAlmostEqual(r1.loc[0, "loo_baseline_likes"], r2.loc[0, "loo_baseline_likes"], places=8)

    def test_live_dataset_gx_contract_when_present(self):
        parquet = resolve_data_dir() / "final" / "capstone_instagram_final.parquet"
        if not parquet.exists():
            self.skipTest("Live capstone_instagram_final.parquet not present in container test-only run.")
        res = run_validation_suite(parquet, write_reports=False)
        self.assertTrue(res["success"], f"GX contract failed: {res['statistics']}")


if __name__ == "__main__":
    unittest.main()
