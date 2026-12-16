# Complete Ethical AI Framework Document (`BAN6800` Final Project — `v3.0.0`)

**System:** Instagram Format-Normalized Pre-Publish Virality Analytics (`instagram-virality-champion`)  
**Owner / Author:** Carlos Héctor Esguerra Arévalo (`Evolve Agency` Operational Context)  
**Scope:** End-to-End Integration across Modules 1–5 and Production Operations

## 1. Core Ethical Principles (Traceable to Module 1 Charter)
1. **Fairness & Size-Neutrality:** Content merit must be judged relative to each creator's own Leave-One-Out (LOO) baseline (`engagement_lift_composite`) rather than raw follower counts (`followers` accounts for only 29.45% of like variance while raw like ICC = 67.24%). Equalized-Odds tier thresholds prevent smaller creators or non-English creators from suffering systematic false-negative exclusion.
2. **Human-in-the-Loop Agency:** Model outputs remain strictly **advisory ranking aids** (`ROC-AUC = 0.6885`, `R² = +0.1517`). Human strategists retain 100% editorial authority; the system never publishes, deletes, or boosts content autonomously.
3. **Radical Transparency & Contestability:** Every prediction carries local TreeSHAP attributions, calibrated uncertainty bounds, Macro/Mega exogenous noise disclaimers (`AUC 0.576–0.639`), and immutable audit logging in `logs/explanation_store.jsonl`.
4. **Privacy & Trade-Secret Preservation:** Raw usernames and coordinates are destroyed before modeling (`acct_<12hex>` SHA-256), post-publish outcome leakage (`fashion_*`, `likes`, `views`) is blocked by `extra='forbid'` HTTP `422`, and client contracts/pricing remain completely excluded under DTSA (`18 U.S.C. § 1836`) and FUTSA (`Fla. Stat. § 688`).

## 2. Ethical Governance Structure (Ongoing Oversight)
| Governance Role | Review Cadence | Accountability & Gate Authority |
| :--- | :--- | :--- |
| **Analytics Lead / MLOps Maintainer** | Weekly CI/CD & Monthly Drift Audit | Executes `src/monitoring.py`, reviews PSI (`>=0.25`) alerts, manages MLflow staging -> production promotion (`src/retrain_pipeline.py`). |
| **Ethics & Data Governance Lead** | Quarterly & Pre-Release Gate | Audits Fairlearn `MetricFrame` Equal-Opportunity TPR DI (`>= 0.80`), verifies small-cell pooling rules (`Mega n_pos < 20`), and approves threshold recalibrations. |
| **Agency Strategist / Editor Lead** | Per-Campaign Pre-Publish Review | Enforces >=14–30 day post-publish ROI maturation checks and overrides scores when cultural/brand nuances apply. |

## 3. Continuous Audit Trail
- **Pipeline Lineage:** `logs/privacy_audit.jsonl` (16-char SHA-256 checksums, dropped PII columns, GX 16/16 validation proof).
- **Decision Traceability:** `logs/explanation_store.jsonl` (SHA-256 request hashes, top 4 TreeSHAP drivers, tier cutoff, counterfactual What-If shift, and latency).
