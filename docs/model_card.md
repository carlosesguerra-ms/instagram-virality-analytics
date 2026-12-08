# Model Card: `instagram-virality-champion` (`v1.0.0`)

## 1. Model Details
- **Model Name & Version:** `instagram-virality-champion` (`v1.0.0`, MLflow Registry Version `1`, alias `@production`)
- **MLflow Run ID:** `ec5ca4a4849c4548a45ecdeebb0e1c2c` (Experiment: `BAN6800-Instagram-Virality-Sprint2`)
- **Repository:** `https://github.com/carlosesguerra-ms/instagram-virality-analytics` (`models/virality_champion_v1.joblib`, `8.93 MB`)
- **Architecture:** Cross-Signal Meta-Ensemble combining:
  - `M1`: Regularized Cubic B-Spline GAM-GLM (`LogisticRegression C=0.04` + `HuberRegressor alpha=80.0`)
  - `M2`: 3-Seed Regularized LightGBM GBDT (`num_leaves=15`, `max_depth=4`, `min_child_samples=55`, `reg_lambda=12.0`) with nested-OOF target encoding and native exact TreeSHAP attributions
  - `M3`: 40K-Vocab Word/Char TF-IDF Semantic Towers (`caption`, `image_description`, `hashtags`) fused with bagged 5-seed `MLP(64,32)`
  - `Meta-Stacker`: `LogisticRegression(C=0.10)` classification calibrator + `Ridge(alpha=200.0)` lift regressor over stacked logits and cardinal lift estimates
- **Owner & Context:** Carlos Hector Esguerra Arevalo — Nexford University MSc Data Analytics Capstone (`BAN6800`, Module 4 Sprint 2)
- **License & Privacy Governance:** CC BY-NC 4.0 research corpus (`PHY041/sc4021-travel-opinion-search`); strict DTSA (`18 U.S.C. § 1836`) and FUTSA (`Fla. Stat. § 688`) trade-secret safeguards; all creator IDs SHA-256 hashed (`acct_<12hex>`).

## 2. Intended Use & Out-of-Scope Applications
- **Intended Use:** Human-in-the-loop pre-publish creative scoring and prescriptive ranking for small and medium-sized business (SMB) social media workflows (`Nano <10K` and `Micro 10K-100K` accounts). Surfaces TreeSHAP attributions and actionable counterfactual suggestions inside the FastAPI `/predict` service and Module 5 stakeholder UI.
- **Primary Decision Thresholds:** Global F1-optimal threshold `0.205`; Fairness-mitigated tier thresholds: `{"Nano (<10K)": 0.235, "Micro (10K-100K)": 0.2075, "Macro (100K-1M)": 0.175, "Mega (1M+)": 0.18, "Unlinked_Followers": 0.2025}`.
- **Out-of-Scope Uses:**
  - Automated publishing or creator penalization without editorial review;
  - Authoritative forecasting on `Macro (100K-1M)` (`AUC 0.5756`) or `Mega (1M+)` (`AUC 0.6389`) celebrity/brand accounts dominated by off-platform PR shocks;
  - Engagement manipulation bots or raw vanity-like optimization.

## 3. Training & Evaluation Data (`n = 6,601` Posts, `805` Accounts)
- **Validated Cohort (`capstone_instagram_final.parquet`):** Filtered from `105,511` raw rows through Module 3's 5-stage Carousel-deduplicated ETL pipeline (`16/16` Great Expectations rules passed).
- **Split Strategy:** 5-Fold `GroupKFold(groups="author_id_hash")` (`0` shared accounts across folds) plus auxiliary `2026` Temporal Holdout (`3,874` pre-2026 train -> `2,727` `2026` test including `972` posts from `186` unseen creators).
- **Leakage Controls:** Strict allowlist barring post-publish metrics (`likes`, `comments_count`, `views`, `er_by_followers`, `loo_*`, `lift_*`) plus forensic quarantine of `fashion_*` annotations (`99.49%` outcome-gated above `3,000` likes -> `+0.064` false AUC jump).

## 4. Quantitative Validation Performance (5-Fold `GroupKFold`)
- **ROC-AUC:** `0.6885 +/- 0.0171` (vs. Majority Dummy `0.5000`, Pure Content `0.5703`)
- **PR-AUC:** `0.3722 +/- 0.0351` (vs. Base Rate `0.2004`)
- **F1 / Precision@Top20% / Brier:** `F1 = 0.4065` | `Prec@20% = 0.3795` (`1.89x` base lift) | `Brier = 0.1480`
- **Continuous Lift Ranking:** `Spearman rho = 0.3404` | `RMSE = 1.0266` | `R2 = +0.1517`
- **Calibration & External Reach:** `ECE = 0.0073` (slope `0.978`); Reels `lift_log_views` validation `Spearman = +0.3480` (`reg = +0.3800`, `p = 3.15e-96`, `n = 3,358`); Extreme Top-5% Breakout `AUC = 0.7545`.
- **Per-Format OOF ROC-AUC:** `Carousel = 0.7009`, `Video/Reel = 0.6924`, `Photo = 0.6305`.
- **2026 Temporal Holdout:** All `2026` `AUC = 0.6580`; Unseen `2026` creators `AUC = 0.7170` (`LGBM = 0.7230`).

## 5. Fairness, Sensitivity & Ethical Caveats
- **Creator-Tier Parity:** Global thresholding leaves Mega FNR at `62.26%` (`TPR DI = 0.5614 < 0.80`). Equalized-Odds Group Threshold Optimization restores four-fifths recall parity (`TPR DI = 0.8389 PASS`; `FNR disparity = 0.0978`) while surfacing explicit Macro/Mega advisory warnings.
- **Language & Format Equity:** Non-English (`AUC 0.7102`) outperforms English (`AUC 0.6734`) with `TPR DI = 0.8322 PASS`.
- **OOF Sensitivity Stress Test (Fold-0):** Under severe VLM & numeric perturbation (`sigma=0.50, 30% flip`), AUC shifts modestly (`0.6962 -> 0.7003`, rank corr `0.9683`).
- **Key Caveats:** Bidirectional LOO baselines couple `seq_post_idx` to timeline position; static VLM descriptions cannot measure Reel audio trends or 3-second spoken retention.
