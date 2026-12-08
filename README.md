# Instagram Format-Normalized Virality Analytics (Module 4 — Sprint 2)

Reproducible end-to-end data pipeline, zero-leakage predictive ensemble (`v1.0.0`), MLflow tracking & model registry, Global/Local TreeSHAP + LIME explainability, Equalized-Odds bias mitigation, and FastAPI `/predict` service for **pre-publish format-normalized organic virality** (`is_viral_format_top20` & `engagement_lift_composite`) in SMB digital marketing workflows.

## Module Continuity (BAN6800 Capstone)
- **Module 1**: Business Vision Document, Ethical AI Charter, Stack & Repo Contract (`>= 5,000` records).
- **Module 2**: Root Cause Analysis, System Architecture, Preliminary Data Dictionary, Agile Kanban & Git Init (`main`, `develop`).
- **Module 3 (Sprint 1)**: Reproducible ETL Pipeline, Apache Airflow DAG, 16-rule Great Expectations Suite, `Dockerfile`, SHA-256 Anonymization, Representation Bias Suite & Privacy Audit Log (`6,601` posts × `58` cols, `805` accounts).
- **Module 4 (Current — Sprint 2, `v1.0.0`)**:
  - `src/features_modeling.py`: Training-serving parity pre-publish feature extraction & covert `fashion_*` leakage quarantine.
  - `src/models_bundle.py`: `ViralityChampionBundle` (`Spline-GAM` + `3-Seed LightGBM` + `40K-TFIDF MLP` + Meta-Stacker) with C++ TreeSHAP & Counterfactual search.
  - `src/train_evaluate.py`: `5-Fold GroupKFold` + `2026` Temporal Holdout + MLflow experiment tracking (`13` runs) & Model Registry (`instagram-virality-champion v1 @production`).
  - `src/fairness_mitigation.py`: Subgroup parity audit + leak-free Equalized-Odds Group Threshold Optimization (`TPR DI: 0.5614 -> 0.8389 PASS`).
  - `src/xai_and_sensitivity.py`: Global TreeSHAP, Local TreeSHAP vs. LIME surrogate fidelity checks, counterfactual flips, and strict Fold-0 out-of-fold noise stress tests.
  - `app/main.py` & `app/schemas.py`: Production FastAPI service (`/health`, `/model-info`, `/predict`) with `extra='forbid'` anti-leakage boundaries.
  - `notebooks/04_shap_xai_fairness_analysis.ipynb`: Executed interactive XAI & fairness evaluation notebook.
  - `docs/model_card.md` & `reports/fairness_metrics_report.md`: Standardized transparency & equity documentation.
- **Module 5 (Upcoming — Sprint 3)**: Executive Stakeholder Storytelling & Interactive Analytics Dashboard UI.

## Quickstart
```bash
# 1. Verify Sprint 1 + Sprint 2 governance, modeling & FastAPI unit tests (10 tests)
python -m unittest discover -s tests -v

# 2. Reproduce full Module 4 training, tuning, XAI, fairness mitigation & MLflow registry
python src/train_evaluate.py

# 3. Inspect MLflow Tracking & Model Registry UI
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5058

# 4. Launch production FastAPI inference API
uvicorn app.main:app --host 127.0.0.1 --port 8000 --app-dir app
```
