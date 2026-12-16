# Algorithmic Impact Assessment (AIA) — `instagram-virality-champion` (`v3.0.0`)

## 1. System Purpose & Decision Surface
The model scores **pre-publish Instagram post concepts** (`Carousel`, `Video/Reel`, `Photo`) to estimate the probability of landing in the creator's **Top-20% format-normalized performance quintile** (`is_viral_format_top20`). It is designed solely for agency creative review workflows, never for hiring, credit, pricing, or automated moderation.

## 2. Empirical Impact & Disparate Impact Evaluation
| Risk Domain | Observed Empirical Metric | Impact Severity | Implemented Control & Residual Risk |
| :--- | :--- | :--- | :--- |
| **Creator Follower-Tier Inequity** | Global cutoff `0.205` yielded `TPR DI = 0.5614 (FAIL)` (`Nano 67.2%` vs `Mega 37.7%`, `29.48 pp` FNR gap). | High | **5-Fold GroupKFold Equalized-Odds Calibration** restored pooled `TPR DI = 0.8389 (PASS)` (`-66.8%` FNR disparity). Macro/Mega predictions emit explicit exogenous-noise warnings. |
| **Temporal Bias Drift (New 2026 Traffic)** | In `2026` alone (`n=2,727`), shorter age windows (`13.8d` vs `475.1d`) shifted predicted scores down (`PSI = 0.4980`), cutting static-cutoff `TPR DI` to `0.5984` (granular) / `0.7419` (pooled). | High | Automated monitoring (`src/monitoring.py`) triggered rolling Equalized-Odds shadow recalibration (`Nano 0.1700`, `Micro 0.1850`, `Large >=100K 0.1550`), restoring `2026 OOF TPR DI = 0.8437 (PASS)`. |
| **Linguistic Script Inequity** | Non-English posts (`n=2,279`) reached `ROC-AUC = 0.7102` vs English `0.6734`; `TPR DI = 0.8322 (PASS)`. | Low | 40K character+word TF-IDF and language-agnostic cues prevent English-only exclusion (`PASS >= 0.80`). |
| **Covert Target Leakage** | Raw `fashion_*` tags existed in 99.49% of >3,019-like posts (`+0.064` fake AUC jump to `0.7522`). | Critical | Permanently quarantined across `features.py`, `features_modeling.py`, `schemas.py` (`extra='forbid'` HTTP `422`), and CI unit tests. |
| **Goodhart / Over-Reliance Harm** | Teams blindly adding overlays or copying hashtags after reading global SHAP bars (`ROC-AUC 0.6885`). | Medium | Neutral **What-If Scenario** framing + mandatory `What the Model CANNOT Do` UI disclosures + 14–30 day actual ROI check. |

## 3. Approval & Contestation Mechanism
Small creators (`Unlinked_Followers` or `Nano`) who receive borderline negative flags may trigger manual creative review cleanly by inspecting local TreeSHAP barriers and testing two neutral What-If alternatives prior to filming.
