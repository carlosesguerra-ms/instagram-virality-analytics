# System Architecture Overview (Updated in Module 3 — Sprint 1)

1. **Stage 1 — Ingestion & Temporal/Spam Filtering (`src/data_pipeline.py`)**: Reads `ig_posts.parquet` (`105,511 x 58`) + `ig_users.parquet` (`121,278 x 10`), drops 198 invalid dates, pre-2022 posts, `1,401` spam rows, and `54,607` duplicate flags -> **`38,361` clean joined rows x `68` cols** (`17,875` creators).
2. **Stage 2 — Carousel Slide Deduplication (`stage2_deduplicate_carousels`)**: Collapses `_1, _2` slide expansions to **`35,800` unique posts** preserving VLM-annotated primary slides.
3. **Stage 3 — LOO Longitudinal Baselines (`compute_loo_account_baselines`)**: Filters `>=5` clean posts/account (`14,448` rows / `1,330` creators) and computes strict Leave-One-Out (`j != i`) weighted log-lift.
4. **Stage 4 — VLM Slice, Anonymization & Firewall (`stage4_slice_targets_and_anonymize`)**: Outputs **`6,601` posts x `58` cols** across **`805` SHA-256 hashed authors** (`acct_*`), dropping all direct PII, geo coordinates, and dead columns while locking the Pre-Publish Allowlist Gate.
5. **Stage 5 — Validation, Bias Suite & Audit (`gx/`, `fairness_audit.py`, `audit_logger.py`)**: Runs 16 Great Expectations rules (100% pass), checks four-fifths Disparate Impact parity across Formats/Tiers/Language/Year, and logs immutable SHA-256 lineage to `logs/privacy_audit.jsonl`.
