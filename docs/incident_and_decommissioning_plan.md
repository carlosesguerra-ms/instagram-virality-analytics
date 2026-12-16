# Incident Response & Ethical Model Decommissioning Plan (`v3.0.0`)

## 1. Severity-Tiered Ethical & Operational Incident Response Plan
| Severity | Trigger Threshold (Verified via `/metrics` & `src/monitoring.py`) | Immediate Containment SLA (< 1 hr) | Root-Cause Remediation & Recovery |
| :--- | :--- | :--- | :--- |
| **P0 — Critical Privacy or Leakage Breach** | Any unmasked PII (`@handle`, `email`, raw `username`) enters Git/logs, OR an unauthorized post-publish outcome bypasses `extra='forbid'` HTTP `422`. | Freeze FastAPI `/predict` (switch traffic to maintenance health response), purge affected log segment, rotate salt/keys if exposed, alert Ethics Lead. | Patch schema regex / ETL blocklist, add permanent regression unit test in `tests/`, verify 100% GX Suite before reopening. |
| **P1 — Fairness Violation or Severe Concept Drift** | Rolling window Equal-Opportunity `TPR DI < 0.80` (observed in raw 2026 static-cutoff audit at `0.5984`) OR window `ROC-AUC < 0.65` OR `ECE > 0.05`. | Enable **Safe Advisory Mode** (suppress binary hit flags in UI, show continuous calibrated rank percentile only + parity warning banner). | Trigger `python src/retrain_pipeline.py --execute` on expanded cohort with `5-Fold GroupKFold` Equalized-Odds recalibration (`TPR DI >= 0.80` gate). |
| **P2 — Covariate / Creative Shift Warning** | Non-recency covariate `PSI >= 0.25` (e.g., `hashtag_count PSI = 1.2230`) or Prediction `PSI >= 0.25` (`0.4980`) while `ROC-AUC >= 0.65`. | Log `RETRAIN_WATCH` state in Prometheus & Tab 5 Governance UI; alert Analytics Lead for scheduled review within 5 business days. | Run shadow cutoff recalibration (`retrain_pipeline.py --dry-run`) and refresh TF-IDF/VLM vocabulary on newest 90-day cohort. |

## 2. Ethical Model Decommissioning Plan
A model version (`v1.0.0` or successor) must be formally **retired** under any of four conditions:
1. Two consecutive quarterly retrains fail to maintain `ROC-AUC >= 0.63` or Equal-Opportunity `TPR DI >= 0.80` without unacceptable false-alarm surges (`FPR > 0.60`).
2. Major Meta/Instagram API or feed-ranking architecture deprecation invalidates core pre-publish creative features.
3. Discovery of systematic Goodhart gaming or unmitigable cultural bias across emerging creator segments.
4. Business transition or superseding causal experimentation platform (`v2.0+`).

### Five-Step Graceful Decommissioning Protocol
1. **30-Day Stakeholder Notice:** Display deprecation banner inside Streamlit Dashboard and `GET /model-info` deprecation header (`Deprecation: true`).
2. **Traffic Ramp-Down & Advisory Freeze:** Transition `/predict` from active ranking to archived baseline comparison; disable campaign automation hooks.
3. **Artifact & Audit Preservation (24 Months):** Transition MLflow Model Registry stage from `Production` -> `Archived`; preserve frozen `Model Card`, `reports/monitoring_report.json`, and `logs/explanation_store.jsonl` (zero PII) for auditability.
4. **Tier-0 / Tier-1 Data Purge:** Permanently delete staging intermediate files beyond retention windows while verifying `logs/privacy_audit.jsonl` completion hash.
5. **Post-Retirement Retrospective:** Document lessons learned (e.g., cover-overlay interactions, follower-normalization lift) for downstream agency playbooks.
