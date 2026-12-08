# Fairness Metrics & Bias Mitigation Report (`v1.0.0`)

## 1. Protected Attributes & Fairness Objectives (Aligned with Modules 1-2)
Anonymized public Instagram records exclude self-reported user demographics (race, gender, age). Consistent with our Module 1 Ethical AI Charter and Module 2 Governance Plan, fairness parity is evaluated across **Creator Follower Tier** (`Nano <10K`, `Micro 10K-100K`, `Macro 100K-1M`, `Mega 1M+`, `Unlinked_Followers`), **Language Group** (`English` vs. `Non-English`), and **Media Format** (`Video/Reel`, `Carousel`, `Photo`). Objectives enforce the four-fifths (`>= 0.80`) Disparate Impact threshold on Selection Rate (Demographic Parity) and True Positive Rate (Equal Opportunity / FNR Parity).

## 2. Pre-Mitigation Subgroup Audit (Locked Global Threshold `0.205`)
- **Creator Tier Summary:** `Demographic Parity Ratio = 0.8432 (PASS)` | `TPR Disparate Impact Ratio = 0.5614 (FAIL < 0.80)` | `FNR Disparity = 0.2948` (`29.48 pp` gap) | `ROC-AUC Gap = 0.1664`.

| Creator Tier | n | ROC-AUC | Threshold | Selection Rate | TPR (Recall) | FNR | Precision | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nano (<10K) | 1,350 | 0.7420 | 0.205 | 0.3904 | 0.6722 | 0.3278 | 0.3814 | 0.4867 |
| Micro (10K-100K) | 1,822 | 0.7206 | 0.205 | 0.3617 | 0.6212 | 0.3788 | 0.3384 | 0.4381 |
| Macro (100K-1M) | 700 | 0.5756 | 0.205 | 0.3986 | 0.4918 | 0.5082 | 0.3226 | 0.3896 |
| Mega (1M+) | 244 | 0.6389 | 0.205 | 0.3361 | 0.3774 | 0.6226 | 0.2439 | 0.2963 |
| Unlinked_Followers | 2,485 | 0.6666 | 0.205 | 0.3730 | 0.5734 | 0.4266 | 0.2654 | 0.3628 |

- **Language Group Equity (`English` vs. `Non-English`):** `DP Ratio = 0.9094 (PASS)` | `TPR DI Ratio = 0.8322 (PASS)` | `ROC-AUC Gap = 0.0368`.

| Language Group | n | ROC-AUC | Selection Rate | TPR | FNR | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| English | 4,322 | 0.6734 | 0.3623 | 0.5506 | 0.4494 | 0.3901 |
| Non-English | 2,279 | 0.7102 | 0.3984 | 0.6616 | 0.3384 | 0.4475 |

## 3. Bias Mitigation Evaluation (`5-Fold GroupKFold` Leak-Free)
1. **In-Processing Inverse Creator-Tier Reweighting (LightGBM):** Weighting observations inversely to tier prevalence improved `TPR DI Ratio` from `0.5614` to `0.7486` (still below `0.80`) at a modest `-0.0058` ROC-AUC cost (`0.6836 -> 0.6778`).
2. **Post-Processing Equalized-Odds Group Threshold Optimization [SELECTED]:** Learning tier-specific cutoffs strictly inside training folds restored **four-fifths TPR Parity to `0.8389` (`PASS >= 0.80`)**, reduced **FNR Disparity from `0.2948` to `0.0978` (`-66.8%`)**, and held overall `F1` steady (`0.4109 -> 0.4094`).

| Creator Tier | n | Median CV Threshold | Selection Rate | TPR (Recall) | FNR | Precision | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nano (<10K) | 1,350 | 0.2350 | 0.3207 | 0.6020 | 0.3980 | 0.4157 | 0.4918 |
| Micro (10K-100K) | 1,822 | 0.2075 | 0.3546 | 0.6072 | 0.3928 | 0.3375 | 0.4338 |
| Macro (100K-1M) | 700 | 0.1750 | 0.4943 | 0.5519 | 0.4481 | 0.2919 | 0.3819 |
| Mega (1M+) | 244 | 0.1800 | 0.4098 | 0.5094 | 0.4906 | 0.2700 | 0.3529 |
| Unlinked_Followers | 2,485 | 0.2025 | 0.3891 | 0.5944 | 0.4056 | 0.2637 | 0.3653 |

## 4. Fairness-Precision Trade-Off & Deployment Policy
Relaxing Macro (`0.175`) and Mega (`0.180`) decision thresholds captures exogenous hits equally cleanly (`TPR = 0.509-0.552`) but elevates Macro FPR (`0.474`). Because celebrity breakouts depend on unobservable off-platform PR rather than controllable craft, the API `/predict` response explicitly pairs Equalized-Odds decisions with reliability tier notices scoping predictive automation to `Nano/Micro` SMB workflows.
