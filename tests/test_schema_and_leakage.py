"""Module 2 Governance Unit Tests: Enforce anti-leakage boundary before Sprint 1 coding."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_pipeline import FORBIDDEN_LEAKAGE_COLUMNS, PRE_PUBLISH_CORE_COLUMNS


class TestSchemaAndLeakage(unittest.TestCase):
    def test_allowlist_and_forbidden_disjoint(self):
        overlap = PRE_PUBLISH_CORE_COLUMNS.intersection(FORBIDDEN_LEAKAGE_COLUMNS)
        self.assertFalse(overlap, f"Leakage boundary violated by columns: {overlap}")

    def test_pii_and_outcomes_excluded_from_features(self):
        for col in ("likes", "comments_count", "views", "username", "full_name", "bio"):
            self.assertIn(col, FORBIDDEN_LEAKAGE_COLUMNS)


if __name__ == "__main__":
    unittest.main()
