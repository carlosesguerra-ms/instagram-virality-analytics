# Instagram Format-Normalized Virality Analytics (`v3.0.0` — Integrated Capstone System)

[![BAN6800 MLOps CI/CD Pipeline](https://github.com/carlosesguerra-ms/instagram-virality-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/carlosesguerra-ms/instagram-virality-analytics/actions/workflows/ci.yml)

**Live Stakeholder, XAI & Production Monitoring Dashboard:** https://instagram-virality-analytics.streamlit.app/  
**GitHub Repository:** https://github.com/carlosesguerra-ms/instagram-virality-analytics

Reproducible end-to-end analytics system uniting **Modules 1–6**: governed data pipeline, zero-leakage predictive ensemble (`v1.0.0`), MLflow tracking & Model Registry, Global/Local TreeSHAP + LIME + counterfactual simulation, Equalized-Odds bias mitigation (`TPR DI = 0.8389 PASS`), privacy-safe **Explanation Store**, FastAPI `/predict` & `/metrics` (Prometheus OpenMetrics), **Evidently-style Drift & Continuous Fairlearn Fairness Monitoring**, automated **MLflow Retraining Pipeline**, **Docker Compose** (pipeline + API + dashboard + Prometheus + Grafana), **GitHub Actions CI/CD**, and complete **Ethical AI & Regulatory Governance** (`GDPR`, `CCPA/CPRA`, non-PHI `HIPAA`, `DTSA`/`FUTSA`).

## End-to-End Module & MLOps Continuity (BAN6800 Capstone)
- **Module 1 (Foundation)**: Vision Document, Ethical AI Charter, Risk Register, and Business Framing for lean SMB marketing teams.
- **Module 2 (Planning)**: Root Cause Analysis, System Architecture, Data Dictionary, Technical RAID Log, Agile Kanban Board & Git Flow setup (`main`, `develop`).
- **Module 3 (Data Pipeline)**: `src/data_pipeline.py`, `dags/instagram_virality_pipeline_dag.py` (Apache Airflow), 16-rule Great Expectations Suite (`gx/`), `Dockerfile`, SHA-256 Anonymization (`acct_*`), Representation Bias Audit (`reports/bias_detection_report.json`), and immutable lineage (`logs/privacy_audit.jsonl`).
- **Module 4 (Modeling, XAI & Fairness `v1.0.0`)**:
  - `src/features_modeling.py`: Training-serving parity pre-publish extraction & covert `fashion_*` leakage quarantine (`+0.0641` illusory AUC trap prevented).
  - `src/models_bundle.py`: `ViralityChampionBundle` (`Spline-GAM` + `3-Seed LightGBM` + `40K-TFIDF MLP` + Meta-Stacker; `5-Fold GroupKFold ROC-AUC = 0.6885`, `Prec@20% = 37.95%` / `1.89x` lift).
  - `src/train_evaluate.py`: `13` MLflow runs & Model Registry (`instagram-virality-champion v1 @production`).
  - `src/fairness_mitigation.py`: `Equalized-Odds` tier cutoffs (`TPR DI: 0.5614 -> 0.8389 PASS`, FNR gap `-66.8%`).
  - `app/main.py` & `app/schemas.py`: FastAPI `/health`, `/model-info`, `/predict`, `/explanations/recent`, `/monitoring/summary`, and `/metrics` with `extra='forbid'` HTTP `422` leakage protection.
- **Module 5 (Stakeholder Communication `v2.0.0`)**:
  - `streamlit_app.py`, `app/dashboard.py`, `app/dashboard_helpers.py`: Interactive **Streamlit + Plotly + Fairlearn** dashboard deployed live on Streamlit Community Cloud.
  - `scripts/api_demo.py`: In-process or live HTTP API verification + leakage attack block test.
- **Final Project Integration (`v3.0.0`, Current)**:
  - `src/explanation_store.py` & `logs/explanation_store.jsonl`: Zero-PII audit store tracking hashed requests, TreeSHAP attributions, counterfactual scenarios, and latencies.
  - `src/monitoring.py`: Reference (`2022–2025`, `n=3,874`) vs. Forward (`2026`, `n=2,727`) drift telemetry (`reports/monitoring_report.json` & `reports/monitoring_dashboard.html`) surfacing `2026` prediction shift (`PSI = 0.4980`), hashtag decline (`PSI = 1.2230`), and static-cutoff parity drift (`TPR DI = 0.5984`).
  - `src/retrain_pipeline.py`: Automated drift-triggered retraining & rolling `5-Fold GroupKFold` Equalized-Odds shadow recalibration (`shadow TPR DI = 0.8437 PASS`) gated by MLflow & 16/16 GX validation.
  - `docker-compose.yml` + `monitoring/` (`Prometheus` + `Grafana`) + `.github/workflows/ci.yml` (`GitHub Actions`) + `render.yaml`.
  - Complete Governance Docs in `docs/`: [`ethical_ai_framework.md`](docs/ethical_ai_framework.md), [`algorithmic_impact_assessment.md`](docs/algorithmic_impact_assessment.md), [`regulatory_compliance_report.md`](docs/regulatory_compliance_report.md), [`incident_and_decommissioning_plan.md`](docs/incident_and_decommissioning_plan.md), [`public_trust_statement.md`](docs/public_trust_statement.md).

## Cloud, Container & Local Quickstart
```bash
# 1. Install runtime + dashboard dependencies
pip install -r requirements.txt

# 2. Run complete unit, leakage, API, dashboard & monitoring test suite
python -m unittest discover -s tests -v

# 3. Verify API scoring + HTTP 422 leakage rejection
python scripts/api_demo.py --inprocess

# 4. Run production drift monitoring & retraining trigger check
python src/monitoring.py --verify
python src/retrain_pipeline.py --dry-run

# 5. Launch full multi-container MLOps stack (Pipeline + API + Dashboard + Prometheus + Grafana)
docker compose up --build

# 6. Local standalone services
uvicorn app.main:app --host 127.0.0.1 --port 8000
streamlit run streamlit_app.py
```

### Multi-Container Ports (`docker-compose.yml`)
- **FastAPI Prediction & Telemetry API:** `http://localhost:8000` (`/docs`, `/predict`, `/metrics`, `/explanations/recent`, `/monitoring/summary`)
- **Interactive Stakeholder, XAI & Governance Dashboard:** `http://localhost:8501`
- **Prometheus Metrics Scraper:** `http://localhost:9090`
- **Grafana MLOps Operations Dashboard:** `http://localhost:3000`
