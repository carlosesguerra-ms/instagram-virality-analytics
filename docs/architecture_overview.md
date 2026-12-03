# System Architecture Overview (Module 2 Plan)

1. **Ingestion & DVC Storage (`data/raw/`)**: Anonymized public scrape snapshots (`ig_posts.parquet`: 105,511 raw rows; `ig_users.parquet`: 121,278 rows) tracked via DVC hashes.
2. **Preparation & Anti-Leakage Firewall (`src/data_pipeline.py`)**: Pseudonymizes creator usernames via SHA-256 (`acct_*`), deduplicates Carousel slides (105,511 raw rows -> 53,930 unique post codes -> >=5,000 multi-post cohort), and drops post-publish engagement/geo/PII columns from model inputs.
3. **Feature & Baseline Store (`src/features.py`)**: Computes Leave-One-Out (LOO) within-account weighted lift targets and builds strictly pre-publish caption, CTA, format, and audited visual overlay/mood indicators.
4. **Validation, Modeling & XAI (`src/train_evaluate.py`)**: Enforces 5-fold `GroupKFold` (disjoint `author_id_hash`) plus forward 2026 temporal holdout using LightGBM, regularized linear models, and TreeSHAP attributions logged in MLflow.
5. **Fairness Audit & Prescriptive UI (`src/fairness_audit.py`, `app/`)**: Verifies parity across Nano (<10K), Micro (10K-100K), Macro (100K-1M), and Mega (1M+) creator tiers prior to deploying the advisory creative ranker.
