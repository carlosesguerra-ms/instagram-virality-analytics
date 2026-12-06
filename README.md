# Instagram Format-Normalized Virality Analytics (Module 3 — Sprint 1)

Reproducible end-to-end data engineering, anti-leakage preparation, validation,
bias detection, anonymization, and privacy audit pipeline for predicting
**pre-publish format-normalized organic virality** (`is_viral_format_top20` &
`engagement_lift_composite`) in digital marketing agency workflows.

## Module Continuity (BAN6800 Capstone)
- **Module 1**: Business Vision Document, Ethical AI Charter, Stack & Repo Contract (`>= 5,000` records).
- **Module 2**: Root Cause Analysis, System Architecture, Preliminary Data Dictionary, Agile Kanban & Git Init (`main`, `develop`).
- **Module 3 (Current — Sprint 1)**: Reproducible ETL Pipeline, Apache Airflow DAG, Great Expectations Validation Suite, `Dockerfile`, SHA-256 Anonymization Plan, Bias Detection Suite, Data Governance Framework, and Privacy Audit Logging outputting the validated **6,601-post x 58-column** modeling Parquet (`805` pseudonymized creator accounts).
- **Module 4 (Upcoming — Sprint 2)**: `GroupKFold` + 2026 Temporal Holdout Modeling, TreeSHAP XAI & Fairness Auditing.
- **Module 5 (Upcoming — Sprint 3)**: Executive Storytelling & Prescriptive Streamlit Playbook UI.

## Repository Structure
```text
instagram-virality-analytics/
├── dags/
│   └── instagram_virality_pipeline_dag.py   # Apache Airflow DAG + local --run-local CLI executor
├── gx/
│   ├── expectations/
│   │   └── instagram_virality_m3_suite.json # Great Expectations 16-rule Data Contract
│   └── run_validation_suite.py              # Validation executor + GX Data Docs HTML/JSON builder
├── src/
│   ├── __init__.py
│   ├── anonymizer.py                        # Deterministic SHA-256 pseudonymization & PII firewall
│   ├── audit_logger.py                      # Append-only JSONL Privacy & Lineage Audit Logger
│   ├── features.py                          # Strictly pre-publish domain & taxonomy transformers
│   ├── data_pipeline.py                     # 5-stage ETL (raw -> clean -> LOO deduplicated cohort)
│   ├── fairness_audit.py                    # Representation bias, missingness & 4/5ths DI checks
│   └── train_evaluate.py                    # Sprint 2 (Module 4) stub — modeling out of scope in M3
├── tests/
│   └── test_schema_and_leakage.py           # Anti-leakage, LOO invariance, dedup, PII & GX unit tests
├── docs/
│   ├── architecture_overview.md
│   ├── data_dictionary.md
│   ├── data_governance_framework.md         # RBAC, data classification, retention & audit logging
│   └── ethics_and_compliance_charter.md
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── environment.yml
```

## Quickstart (Local or Docker)
```bash
# Run end-to-end Sprint 1 DAG + Great Expectations + Bias Detection + Audit Log
python dags/instagram_virality_pipeline_dag.py --run-local

# Run governance and data engineering unit tests
python -m unittest discover -s tests -v

# Build & run containerized pipeline (mount capstone data directory)
docker build -t instagram-virality-pipeline:m3 .
docker run --rm -v "$(pwd)/data:/app/data" instagram-virality-pipeline:m3
```
