# Instagram Format-Normalized Virality Analytics (`v2.0.0` — Modules 1–5)

**Live Stakeholder & Fairness Dashboard:** https://instagram-virality-analytics.streamlit.app/

Reproducible end-to-end data pipeline, zero-leakage predictive ensemble (`v1.0.0`), MLflow tracking & model registry, Global/Local TreeSHAP + LIME explainability, Equalized-Odds bias mitigation, FastAPI `/predict` service, and interactive **Streamlit + Plotly + Fairlearn Stakeholder Dashboard** (`streamlit_app.py`) for **pre-publish format-normalized organic virality** (`is_viral_format_top20` & `engagement_lift_composite`) in SMB digital marketing workflows.

## Module Continuity (BAN6800 Capstone)
- **Module 1**: Business Vision Document, Ethical AI Charter, Stack & Repo Contract (`>= 5,000` records).
- **Module 2**: Root Cause Analysis, System Architecture, Preliminary Data Dictionary, Agile Kanban & Git Init (`main`, `develop`).
- **Module 3 (Sprint 1)**: Reproducible ETL Pipeline, Apache Airflow DAG, 16-rule Great Expectations Suite, `Dockerfile`, SHA-256 Anonymization, Representation Bias Suite & Privacy Audit Log (`6,601` posts × `58` cols, `805` accounts).
- **Module 4 (Sprint 2, `v1.0.0`)**:
  - `src/features_modeling.py`: Training-serving parity pre-publish feature extraction & covert `fashion_*` leakage quarantine.
  - `src/models_bundle.py`: `ViralityChampionBundle` (`Spline-GAM` + `3-Seed LightGBM` + `40K-TFIDF MLP` + Meta-Stacker) with C++ TreeSHAP & Counterfactual search.
  - `src/train_evaluate.py`: `5-Fold GroupKFold` + `2026` Temporal Holdout + MLflow experiment tracking (`13` runs) & Model Registry (`instagram-virality-champion v1 @production`).
  - `src/fairness_mitigation.py`: Subgroup parity audit + leak-free Equalized-Odds Group Threshold Optimization (`TPR DI: 0.5614 -> 0.8389 PASS`).
  - `src/xai_and_sensitivity.py`: Global TreeSHAP, Local TreeSHAP vs. LIME surrogate fidelity checks, counterfactual flips, and strict Fold-0 out-of-fold noise stress tests.
  - `app/main.py` & `app/schemas.py`: Production FastAPI service (`/health`, `/model-info`, `/predict`) with `extra='forbid'` anti-leakage boundaries.
- **Module 5 (Sprint 3, Current)**:
  - `streamlit_app.py`, `app/dashboard.py`, `app/dashboard_helpers.py`: Interactive **Streamlit + Plotly + Fairlearn** Stakeholder & Ethical Compliance Dashboard featuring plain-language results, live pre-publish draft scoring, side-by-side What-If simulation, Fairlearn `MetricFrame` tier parity inspection, and SHAP vs. LIME case study comparisons.
  - `scripts/api_demo.py`: Reproducible Python API Demo exercising `/health`, `/model-info`, valid `/predict` scoring, and HTTP `422` leakage blocking (`extra='forbid'`).
  - `tests/test_dashboard_and_api_demo.py`: Automated verification of Pydantic presets, Fairlearn parity metrics, plain-English feature translations, live What-If deltas, and API demo checks.

## Cloud & Local Quickstart
```bash
# Runtime + Dashboard dependencies (used by Streamlit Cloud / Hugging Face Spaces)
pip install -r requirements.txt

# Optional: full MLflow / Airflow / Great Expectations training & ETL dependencies
# pip install -r requirements-dev.txt

# 1. Verify Sprint 1 + Sprint 2 + Sprint 3 unit & API integration tests (15 tests)
python -m unittest discover -s tests -v

# 2. Run API Demo script (in-process or against live uvicorn server)
python scripts/api_demo.py --inprocess

# 3. Launch production FastAPI inference API
uvicorn app.main:app --host 127.0.0.1 --port 8000 --app-dir app

# 4. Launch Interactive Stakeholder & Fairness Dashboard locally
streamlit run streamlit_app.py
```
