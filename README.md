# Pre-Publish Instagram Content Virality Forecasting & Creative Decision-Support

**BAN6800: Data Analytics Capstone | Nexford University**
**Author:** Carlos Héctor Esguerra Arévalo

## Project Overview & Milestone Roadmap
This repository implements the modular analytics architecture chartered in **Module 1 (Vision Document)** and planned in **Module 2 (Project Overview Report)** for lean digital marketing agency pre-publish content valuation.

| Module | Milestone Status | Core Deliverables |
| :--- | :--- | :--- |
| Module 1 | Completed | Business Analytics Project Vision Document, Ethical AI Charter, Stack Matrix |
| **Module 2** | **Active (Current)** | **Root Cause Analysis, Architecture Diagram, Repo Init, RAID Log, Data Dictionary, Compliance Plan** |
| Module 3 | Planned (Sprint 1) | Carousel deduplication, SHA-256 anonymization, LOO within-account normalization, leakage tests |
| Module 4 | Planned (Sprints 2-3) | `GroupKFold` + 2026 Temporal Holdout validation, LightGBM/Ridge, TreeSHAP & Creator-Tier Fairness |
| Module 5 | Planned (Sprint 4) | Interactive Draft Scorer UI (`app/`) & Prescriptive Agency Creative Playbook |

## Repository Structure (Aligned with Module 1 Charter)
```text
instagram-virality-analytics/
├── README.md
├── requirements.txt
├── environment.yml
├── docs/
│   ├── architecture_overview.md
│   ├── data_dictionary.md
│   └── ethics_and_compliance_charter.md
├── data/                     # DVC pointers only; zero raw PII committed
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── splits/
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py      # Sprint 1: Ingestion, deduplication, LOO baselines, leakage firewall
│   ├── features.py           # Sprint 2: Draft-time NLP/CTA & VLM attribute builders
│   ├── train_evaluate.py     # Sprint 2-3: GroupKFold + temporal CV + TreeSHAP
│   └── fairness_audit.py     # Sprint 3: Nano/Micro/Macro/Mega & language parity audit
├── app/                      # Sprint 4: Prescriptive creative dashboard & draft ranker
└── tests/
    └── test_schema_and_leakage.py
```

## Quickstart Setup
```bash
pip install -r requirements.txt
# OR: conda env create -f environment.yml && conda activate ig-virality-analytics
pytest tests/
```
