# Data Governance, Anonymization & Privacy Framework (Module 3 — Sprint 1)

## 1. Data Classification & Access Control (RBAC)
| Tier | Artifact | Classification | Authorized Roles | Controls |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0** | `data/raw/ig_posts.parquet`, `ig_users.parquet` | Restricted Raw | Data Engineer only | Local encrypted workspace / DVC hash lock; excluded from Git |
| **Tier 1** | `data/processed/instagram_posts_2022_2026_clean.parquet` | Internal Staging | Data Engineer | Temporal & spam-filtered staging; pending SHA-256 sweep |
| **Tier 2** | `data/final/capstone_instagram_final.parquet` | Curated Pseudonymized | Data Engineer, ML Engineer | Direct PII & coordinates dropped; `acct_<12hex>` IDs; 16-rule GX contract |
| **Tier 3** | `reports/*.json`, Agency Playbook Aggregates | Advisory Output | Agency Strategist, Client Reviewer | Aggregated insights only; zero account-level PII or DTSA/FUTSA secrets |

## 2. Anonymization & PII Removal Protocol (`src/anonymizer.py`)
- **Creator ID Pseudonymization**: Raw `username` values are converted via SHA-256 (`acct_<12hex>`) to group longitudinal history without exposing creator handles.
- **Explicit Column Drop**: `username`, `full_name`, `bio`, `profile_pic_url`, `email`, `phone`, `location_name`, `location_lat`, and `location_lng` are permanently removed prior to modeling export.
- **Inline Text Scrubbing**: Optional regex sanitizer (`scrub_text_pii`) masks `@mentions`, emails, and phone numbers in text audit views.

## 3. Data Retention & Trade-Secret Policy (DTSA / FUTSA / GDPR / CCPA)
- **Raw Staging Retention**: `90 days` post-capstone validation; purged once curated Tier-2 artifacts pass SHA-256 checksum parity.
- **Curated Modeling Cohort**: Retained up to `24 months` solely for academic reproducibility (`BAN6800`) and non-PII modeling benchmarks.
- **Trade Secrets**: Compliant with DTSA (`18 U.S.C. § 1836`) and FUTSA (`Fla. Stat. § 688`); no agency client rosters, contract fees, or proprietary pricing formulas stored.

## 4. Immutable Privacy Audit Logging (`src/audit_logger.py`)
Every DAG stage writes an append-only JSONL entry to `logs/privacy_audit.jsonl` recording UTC timestamp, `run_id`, `actor_role`, input/output row counts, dropped PII columns, and 16-char SHA-256 file digests.
