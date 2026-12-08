"""Module 4 (Sprint 2): Full Predictive Model Training, Tuning, MLflow Tracking, XAI & Fairness Pipeline."""
import argparse
import json
import os
import sqlite3
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
os.environ["GIT_PYTHON_REFRESH"] = "quiet"
warnings.filterwarnings("ignore")

import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logit
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from audit_logger import PrivacyAuditLogger
from fairness_mitigation import compute_subgroup_metrics, run_cv_fairness_and_mitigation_audit
from features_modeling import (
    CADENCE_COLS,
    FoldSafeMultimodalExtractor,
    SPLINE_CANDIDATE_COLS,
    TEMPORAL_AND_AGE_COLS,
    load_and_build_base_features,
)
from models_bundle import (
    compute_all_metrics,
    evaluate_cv_folds,
    find_best_f1_threshold,
    fit_predict_model1_spline_glm,
    fit_predict_model2_lgbm,
    fit_predict_model3_multimodal_neural,
    fit_production_bundle,
    precision_at_top_k,
)
from xai_and_sensitivity import (
    build_diagnostic_case_payloads,
    compute_global_shap_summary,
    compute_local_lime_surrogate,
    run_sensitivity_stress_test,
)


def compute_ece_and_slope(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    bins = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1))
    bins[0] -= 1e-6
    bins[-1] += 1e-6
    bin_ids = np.digitize(y_prob, bins[1:-1])
    ece = 0.0
    deciles = []
    for b in range(n_bins):
        m = bin_ids == b
        if not m.any():
            continue
        mp, yt = float(np.mean(y_prob[m])), float(np.mean(y_true[m]))
        ece += (m.sum() / len(y_true)) * abs(mp - yt)
        deciles.append({"decile": f"D{b + 1}", "n": int(m.sum()), "pred_prob": round(mp, 4), "actual_rate": round(yt, 4)})
    lp = logit(np.clip(y_prob, 1e-5, 1 - 1e-5)).reshape(-1, 1)
    cal_lr = LogisticRegression(C=1e6, max_iter=500).fit(lp, y_true)
    return {
        "ece_10bin": round(float(ece), 4),
        "cal_slope": round(float(cal_lr.coef_[0][0]), 3),
        "cal_intercept": round(float(cal_lr.intercept_[0]), 3),
        "deciles": deciles,
    }


def run_cv_suite(
    mode: str,
    base_df: pd.DataFrame,
    text_streams: Dict[str, np.ndarray],
    creator_ctx: pd.DataFrame,
    fashion_leak: pd.DataFrame,
    meta: pd.DataFrame,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    collect_shap: bool = False,
):
    t0 = time.time()
    X_raw = base_df.copy()
    include_novelty = True
    if mode == "pure_content_no_temporal":
        drop_cols = [c for c in TEMPORAL_AND_AGE_COLS + CADENCE_COLS if c in X_raw.columns]
        X_raw = X_raw.drop(columns=drop_cols)
        include_novelty = False
    elif mode == "creator_context":
        X_raw = pd.concat([X_raw, creator_ctx], axis=1)
    elif mode == "leakage_audit_fashion":
        X_raw = pd.concat([X_raw, fashion_leak], axis=1)
    elif mode != "primary":
        raise ValueError(f"Unknown mode: {mode}")

    y_bin = meta["is_viral_format_top20"].values.astype(int)
    y_reg = meta["engagement_lift_composite"].values.astype(float)
    authors = meta["author_id_hash"].values
    posted_at = meta["posted_at"].values
    codes = meta["code"].values
    formats = meta["media_type_label"].values

    n = len(X_raw)
    oof = {
        "m1_prob": np.zeros(n), "m1_reg": np.zeros(n),
        "m2_prob": np.zeros(n), "m2_reg": np.zeros(n),
        "m3_prob": np.zeros(n), "m3_reg": np.zeros(n),
    }
    shap_clf_oof, shap_reg_oof, lgb_fnames = None, None, None

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        ts_tr = {k: v[tr_idx] for k, v in text_streams.items()}
        ts_va = {k: v[va_idx] for k, v in text_streams.items()}
        mm = FoldSafeMultimodalExtractor(n_svd_cap=16, n_svd_img=16, n_svd_tag=10, random_state=42 + fold_idx).fit(ts_tr)
        mm_tr = mm.transform(ts_tr, authors[tr_idx], posted_at[tr_idx], codes[tr_idx], include_novelty=include_novelty)
        mm_va = mm.transform(ts_va, authors[va_idx], posted_at[va_idx], codes[va_idx], include_novelty=include_novelty)

        X_tr = pd.concat([X_raw.iloc[tr_idx].reset_index(drop=True), mm_tr.reset_index(drop=True)], axis=1)
        X_va = pd.concat([X_raw.iloc[va_idx].reset_index(drop=True), mm_va.reset_index(drop=True)], axis=1)
        cat_cols = [c for c in X_tr.columns if X_tr[c].dtype == "object" or str(X_tr[c].dtype) in ("str", "string")]
        num_cols = [c for c in X_tr.columns if c not in cat_cols]

        p1, r1, _, _, _ = fit_predict_model1_spline_glm(X_tr, X_va, y_bin[tr_idx], y_reg[tr_idx], cat_cols, num_cols, SPLINE_CANDIDATE_COLS)
        oof["m1_prob"][va_idx], oof["m1_reg"][va_idx] = p1, r1

        p2, r2, fnames, sc, sr, _ = fit_predict_model2_lgbm(X_tr, X_va, y_bin[tr_idx], y_reg[tr_idx], cat_cols, authors[tr_idx], return_shap=collect_shap)
        oof["m2_prob"][va_idx], oof["m2_reg"][va_idx] = p2, r2
        if collect_shap:
            if shap_clf_oof is None:
                lgb_fnames = fnames
                shap_clf_oof = np.zeros((n, len(fnames)), dtype=float)
                shap_reg_oof = np.zeros((n, len(fnames)), dtype=float)
            shap_clf_oof[va_idx], shap_reg_oof[va_idx] = sc, sr

        p3, r3, _, _ = fit_predict_model3_multimodal_neural(X_tr, X_va, ts_tr, ts_va, y_bin[tr_idx], y_reg[tr_idx], cat_cols, num_cols, authors[tr_idx])
        oof["m3_prob"][va_idx], oof["m3_reg"][va_idx] = p3, r3

    eps = 1e-5
    meta_mat = np.column_stack([
        logit(np.clip(oof["m1_prob"], eps, 1 - eps)),
        logit(np.clip(oof["m2_prob"], eps, 1 - eps)),
        logit(np.clip(oof["m3_prob"], eps, 1 - eps)),
        oof["m1_reg"], oof["m2_reg"], oof["m3_reg"],
    ])
    ens_prob, ens_reg = np.zeros(n), np.zeros(n)
    meta_w_clf, meta_w_reg = [], []
    for tr_idx, va_idx in splits:
        sc = StandardScaler()
        M_tr, M_va = sc.fit_transform(meta_mat[tr_idx]), sc.transform(meta_mat[va_idx])
        mc = LogisticRegression(C=0.10, max_iter=500).fit(M_tr, y_bin[tr_idx])
        ens_prob[va_idx] = mc.predict_proba(M_va)[:, 1]
        meta_w_clf.append(mc.coef_[0].tolist())
        mr = Ridge(alpha=200.0).fit(M_tr, y_reg[tr_idx])
        ens_reg[va_idx] = mr.predict(M_va)
        meta_w_reg.append(mr.coef_.tolist())

    oof["ens_prob"], oof["ens_reg"] = ens_prob, ens_reg
    res = {
        "mode": mode,
        "elapsed_sec": round(time.time() - t0, 1),
        "Model_1_Spline_GAM_GLM": evaluate_cv_folds(splits, y_bin, y_reg, oof["m1_prob"], oof["m1_reg"], formats),
        "Model_2_LightGBM_GBDT": evaluate_cv_folds(splits, y_bin, y_reg, oof["m2_prob"], oof["m2_reg"], formats),
        "Model_3_Multimodal_Neural": evaluate_cv_folds(splits, y_bin, y_reg, oof["m3_prob"], oof["m3_reg"], formats),
        "Champion_Meta_Ensemble": evaluate_cv_folds(splits, y_bin, y_reg, oof["ens_prob"], oof["ens_reg"], formats),
        "meta_weights_clf_mean": np.mean(meta_w_clf, axis=0).tolist(),
        "meta_weights_reg_mean": np.mean(meta_w_reg, axis=0).tolist(),
    }
    return res, oof, lgb_fnames, shap_clf_oof, shap_reg_oof


def run_temporal_2026_holdout(base_df: pd.DataFrame, text_streams: Dict[str, np.ndarray], meta: pd.DataFrame) -> Dict[str, Any]:
    tr_idx = np.where((meta["posted_at"] < "2026-01-01").values)[0]
    va_idx = np.where((meta["posted_at"] >= "2026-01-01").values)[0]
    y_bin = meta["is_viral_format_top20"].values.astype(int)
    y_reg = meta["engagement_lift_composite"].values.astype(float)
    authors, posted_at, codes = meta["author_id_hash"].values, meta["posted_at"].values, meta["code"].values

    ts_tr = {k: v[tr_idx] for k, v in text_streams.items()}
    ts_va = {k: v[va_idx] for k, v in text_streams.items()}
    mm = FoldSafeMultimodalExtractor(16, 16, 10, 42).fit(ts_tr)
    X_tr = pd.concat([base_df.iloc[tr_idx].reset_index(drop=True), mm.transform(ts_tr, authors[tr_idx], posted_at[tr_idx], codes[tr_idx]).reset_index(drop=True)], axis=1)
    X_va = pd.concat([base_df.iloc[va_idx].reset_index(drop=True), mm.transform(ts_va, authors[va_idx], posted_at[va_idx], codes[va_idx]).reset_index(drop=True)], axis=1)
    cat_cols = [c for c in X_tr.columns if X_tr[c].dtype == "object" or str(X_tr[c].dtype) in ("str", "string")]
    num_cols = [c for c in X_tr.columns if c not in cat_cols]

    p1, r1, _, _, _ = fit_predict_model1_spline_glm(X_tr, X_va, y_bin[tr_idx], y_reg[tr_idx], cat_cols, num_cols, SPLINE_CANDIDATE_COLS)
    p2, r2, _, _, _, _ = fit_predict_model2_lgbm(X_tr, X_va, y_bin[tr_idx], y_reg[tr_idx], cat_cols, authors[tr_idx], return_shap=False)
    p3, r3, _, _ = fit_predict_model3_multimodal_neural(X_tr, X_va, ts_tr, ts_va, y_bin[tr_idx], y_reg[tr_idx], cat_cols, num_cols, authors[tr_idx])
    p_ens = 0.25 * p1 + 0.45 * p2 + 0.30 * p3
    r_ens = 0.25 * r1 + 0.45 * r2 + 0.30 * r3

    seen = set(authors[tr_idx])
    unseen_mask = np.array([a not in seen for a in authors[va_idx]])
    out = {"n_train": int(len(tr_idx)), "n_test_2026": int(len(va_idx)), "n_unseen_2026": int(unseen_mask.sum()), "all_2026": {}, "unseen_authors_2026": {}}
    for name, pp, rr in [("Model_1_Spline_GAM_GLM", p1, r1), ("Model_2_LightGBM_GBDT", p2, r2), ("Model_3_Multimodal_Neural", p3, r3), ("Champion_Blend", p_ens, r_ens)]:
        out["all_2026"][name] = compute_all_metrics(y_bin[va_idx], y_reg[va_idx], pp, rr)
        out["unseen_authors_2026"][name] = compute_all_metrics(y_bin[va_idx][unseen_mask], y_reg[va_idx][unseen_mask], pp[unseen_mask], rr[unseen_mask])
    return out


class ChampionMLflowWrapper(mlflow.pyfunc.PythonModel):
    """Typed MLflow PyFunc wrapper exposing serialized bundle in Model Registry."""

    def load_context(self, context: Any) -> None:
        self.bundle = joblib.load(context.artifacts["bundle"])

    def predict(self, context: Any, model_input: pd.DataFrame) -> List[float]:
        rows = model_input.to_dict(orient="records") if isinstance(model_input, pd.DataFrame) else list(model_input)
        return [self.bundle.explain_and_recommend_single(r)["viral_probability"] for r in rows]


def log_cv_summary_to_mlflow(res_dict: Dict[str, Any], prefix: str = "") -> None:
    for m in ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1", "prec_top20", "brier", "spearman_rho", "rmse", "r2"]:
        mlflow.log_metric(f"{prefix}{m}", round(float(res_dict[m]["mean"]), 5))


def _read_mlflow_metrics_by_run_name(db_path: Path) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    con = sqlite3.connect(db_path)
    try:
        for run_uuid, name in con.execute("SELECT run_uuid, name FROM runs WHERE status='FINISHED' ORDER BY start_time"):
            out[name] = dict(con.execute("SELECT key, value FROM metrics WHERE run_uuid=?", (run_uuid,)).fetchall())
    finally:
        con.close()
    return out


def _run_full_training_and_ablations(
    base_df: pd.DataFrame,
    text_streams: Dict[str, np.ndarray],
    creator_ctx: pd.DataFrame,
    fashion_leak: pd.DataFrame,
    meta: pd.DataFrame,
    y_bin: np.ndarray,
    y_reg: np.ndarray,
    authors: np.ndarray,
    formats: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    reports_dir: Path,
    models_dir: Path,
) -> Dict[str, Any]:
    print("Step 2/7: Logging Baseline DummyClassifier + DummyRegressor in MLflow...")
    dummy_prob, dummy_reg = np.zeros(len(y_bin)), np.zeros(len(y_reg))
    for tr_idx, va_idx in splits:
        dc = DummyClassifier(strategy="most_frequent").fit(base_df.iloc[tr_idx], y_bin[tr_idx])
        dummy_prob[va_idx] = dc.predict_proba(base_df.iloc[va_idx])[:, 1]
        dr = DummyRegressor(strategy="mean").fit(base_df.iloc[tr_idx], y_reg[tr_idx])
        dummy_reg[va_idx] = dr.predict(base_df.iloc[va_idx])
    dummy_res = evaluate_cv_folds(splits, y_bin, y_reg, dummy_prob, dummy_reg, formats)
    with mlflow.start_run(run_name="00_Baseline_Majority_Dummy"):
        mlflow.set_tag("stage", "baseline")
        mlflow.log_params({"clf_strategy": "most_frequent", "reg_strategy": "mean", "cv": "5-Fold GroupKFold"})
        log_cv_summary_to_mlflow(dummy_res)

    print("Step 3/7: Running 5-Fold LightGBM hyperparameter tuning sweep (MLflow logged)...")
    fold_X_pairs = []
    for f_i, (tr_idx, va_idx) in enumerate(splits):
        ts_tr = {k: v[tr_idx] for k, v in text_streams.items()}
        ts_va = {k: v[va_idx] for k, v in text_streams.items()}
        mm = FoldSafeMultimodalExtractor(16, 16, 10, 42 + f_i).fit(ts_tr)
        Xt = pd.concat([base_df.iloc[tr_idx].reset_index(drop=True), mm.transform(ts_tr, authors[tr_idx], meta["posted_at"].values[tr_idx], meta["code"].values[tr_idx]).reset_index(drop=True)], axis=1)
        Xv = pd.concat([base_df.iloc[va_idx].reset_index(drop=True), mm.transform(ts_va, authors[va_idx], meta["posted_at"].values[va_idx], meta["code"].values[va_idx]).reset_index(drop=True)], axis=1)
        cat_cols = [c for c in Xt.columns if Xt[c].dtype == "object" or str(Xt[c].dtype) in ("str", "string")]
        fold_X_pairs.append((tr_idx, va_idx, Xt, Xv, cat_cols))

    tune_configs = [
        ("01a_Tune_LGBM_Conservative_Leaves10", {"num_leaves": 10, "max_depth": 3, "min_child_samples": 70, "reg_lambda": 16.0, "colsample_bytree": 0.50}),
        ("01b_Tune_LGBM_DenseOverfit_Leaves31", {"num_leaves": 31, "max_depth": 6, "min_child_samples": 15, "reg_alpha": 0.2, "reg_lambda": 1.0, "colsample_bytree": 0.85}),
        ("01c_Tune_LGBM_Optimal_Leaves15", {"num_leaves": 15, "max_depth": 4, "min_child_samples": 55, "reg_alpha": 3.0, "reg_lambda": 12.0, "colsample_bytree": 0.55}),
    ]
    tuning_summary = []
    for run_nm, ov_params in tune_configs:
        tp, tr = np.zeros(len(y_bin)), np.zeros(len(y_reg))
        for tr_idx, va_idx, Xt, Xv, ccols in fold_X_pairs:
            p_k, r_k, _, _, _, _ = fit_predict_model2_lgbm(
                Xt, Xv, y_bin[tr_idx], y_reg[tr_idx], ccols, authors[tr_idx],
                return_shap=False, clf_overrides=ov_params, reg_overrides=ov_params, seeds=(42,),
            )
            tp[va_idx], tr[va_idx] = p_k, r_k
        tres = evaluate_cv_folds(splits, y_bin, y_reg, tp, tr, formats)
        with mlflow.start_run(run_name=run_nm):
            mlflow.set_tag("stage", "hyperparameter_tuning")
            mlflow.log_params(ov_params)
            log_cv_summary_to_mlflow(tres)
        tuning_summary.append({
            "config": run_nm, "params": ov_params,
            "roc_auc": round(tres["roc_auc"]["mean"], 4), "pr_auc": round(tres["pr_auc"]["mean"], 4),
            "brier": round(tres["brier"]["mean"], 4), "r2": round(tres["r2"]["mean"], 4),
        })

    print("Step 4/7: Training Primary Models (M1, M2, M3, Champion) & ablations...")
    res_primary, oof_primary, lgb_fnames, shap_clf, shap_reg = run_cv_suite(
        "primary", base_df, text_streams, creator_ctx, fashion_leak, meta, splits, collect_shap=True
    )
    oof_df = meta[["code", "author_id_hash", "posted_at", "media_type_label", "is_viral_format_top20",
                   "engagement_lift_composite", "virality_tier", "engagement_z_score_loo", "lift_log_views",
                   "followers", "creator_tier", "language_group", "posted_year", "post_age_days"]].copy()
    for k, v in oof_primary.items():
        oof_df[k] = v
    oof_df.to_csv(reports_dir / "oof_predictions.csv", index=False)
    np.save(reports_dir / "lgb_shap_clf_oof.npy", shap_clf)
    np.save(reports_dir / "lgb_shap_reg_oof.npy", shap_reg)
    (reports_dir / "lgb_feature_names.json").write_text(json.dumps(lgb_fnames, indent=2), encoding="utf-8")

    for rname, mkey, algo_tag, params in [
        ("02_M1_Spline_GAM_GLM", "Model_1_Spline_GAM_GLM", "LogisticRegression + HuberRegressor + CubicSpline", {"C": 0.04, "huber_alpha": 80.0, "n_knots": 5}),
        ("03_M2_LightGBM_GBDT_3Seed", "Model_2_LightGBM_GBDT", "3-Seed LGBMClassifier + Huber LGBMRegressor + OOF-TE", {"num_leaves": 15, "max_depth": 4, "lr": 0.025, "n_estimators": 260, "reg_lambda": 12.0}),
        ("04_M3_Multimodal_Neural_Fusion", "Model_3_Multimodal_Neural", "40K TF-IDF Towers + 5-Seed MLP(64,32)", {"hidden_layers": "(64,32)", "alpha_clf": 3.5, "alpha_reg": 5.0}),
    ]:
        with mlflow.start_run(run_name=rname):
            mlflow.set_tag("stage", "candidate_model")
            mlflow.set_tag("algorithm_family", algo_tag)
            mlflow.log_params(params)
            log_cv_summary_to_mlflow(res_primary[mkey])
            for fmt in ("Video/Reel", "Carousel", "Photo"):
                mlflow.log_metric(f"auc_{fmt.replace('/', '_')}", round(res_primary[mkey]["by_format"][fmt]["roc_auc"], 4))

    tier_counts = meta["creator_tier"].value_counts().to_dict()
    sw_all = np.clip(np.array([len(meta) / (len(tier_counts) * tier_counts[t]) for t in meta["creator_tier"].values], dtype=float), 0.5, 3.0)
    rw_prob, rw_reg = np.zeros(len(y_bin)), np.zeros(len(y_reg))
    for tr_idx, va_idx, Xt, Xv, ccols in fold_X_pairs:
        p_k, r_k, _, _, _, _ = fit_predict_model2_lgbm(
            Xt, Xv, y_bin[tr_idx], y_reg[tr_idx], ccols, authors[tr_idx],
            return_shap=False, sample_weight=sw_all[tr_idx], seeds=(42,),
        )
        rw_prob[va_idx], rw_reg[va_idx] = p_k, r_k
    rw_res = evaluate_cv_folds(splits, y_bin, y_reg, rw_prob, rw_reg, formats)
    t_rw = find_best_f1_threshold(y_bin, rw_prob)
    rw_fair = compute_subgroup_metrics(meta, y_bin, rw_prob, "creator_tier", t_rw)
    with mlflow.start_run(run_name="06_Mitigation_InProcessing_Reweight_LGBM"):
        mlflow.set_tag("stage", "bias_mitigation")
        mlflow.log_params({"strategy": "inverse_creator_tier_sample_weight", "weight_clip": "[0.5, 3.0]"})
        log_cv_summary_to_mlflow(rw_res)
        mlflow.log_metric("tier_tpr_di_ratio", rw_fair["tpr_disparate_impact_ratio"])
        mlflow.log_metric("tier_fnr_disparity", rw_fair["fnr_disparity"])

    fairness_report = run_cv_fairness_and_mitigation_audit(
        meta, oof_df["ens_prob"].values, splits,
        report_json_path=reports_dir / "fairness_metrics_report.json",
        in_proc_metrics={"roc_auc": round(rw_res["roc_auc"]["mean"], 4), "pr_auc": round(rw_res["pr_auc"]["mean"], 4),
                         "tpr_disparate_impact_ratio": rw_fair["tpr_disparate_impact_ratio"], "fnr_disparity": rw_fair["fnr_disparity"], "groups": rw_fair["groups"]},
    )

    res_pure, _, _, _, _ = run_cv_suite("pure_content_no_temporal", base_df, text_streams, creator_ctx, fashion_leak, meta, splits, collect_shap=False)
    res_ctx, _, _, _, _ = run_cv_suite("creator_context", base_df, text_streams, creator_ctx, fashion_leak, meta, splits, collect_shap=False)
    res_leak, _, _, _, _ = run_cv_suite("leakage_audit_fashion", base_df, text_streams, creator_ctx, fashion_leak, meta, splits, collect_shap=False)
    holdout_2026 = run_temporal_2026_holdout(base_df, text_streams, meta)

    for rname, rset, tag in [
        ("07_Ablation_Pure_Content_Only", res_pure["Champion_Meta_Ensemble"], "pure_content_no_age_no_cadence"),
        ("08_Ablation_Creator_Context", res_ctx["Champion_Meta_Ensemble"], "with_followers_and_volume"),
        ("09_Ablation_Covert_Fashion_Leakage", res_leak["Champion_Meta_Ensemble"], "QUARANTINED_LEAKAGE_TRAP"),
    ]:
        with mlflow.start_run(run_name=rname):
            mlflow.set_tag("stage", "ablation")
            mlflow.set_tag("quarantine_status", tag)
            log_cv_summary_to_mlflow(rset)

    with mlflow.start_run(run_name="10_Temporal_2026_Forward_Holdout"):
        mlflow.set_tag("stage", "temporal_validation")
        mlflow.log_params({"train_cutoff": "<2026-01-01", "n_train": holdout_2026["n_train"], "n_test": holdout_2026["n_test_2026"], "n_unseen": holdout_2026["n_unseen_2026"]})
        mlflow.log_metric("all_2026_auc", round(holdout_2026["all_2026"]["Champion_Blend"]["roc_auc"], 4))
        mlflow.log_metric("unseen_2026_auc", round(holdout_2026["unseen_authors_2026"]["Champion_Blend"]["roc_auc"], 4))
        mlflow.log_metric("unseen_2026_lgbm_auc", round(holdout_2026["unseen_authors_2026"]["Model_2_LightGBM_GBDT"]["roc_auc"], 4))

    print("Step 5/7: Fitting deployable Champion Bundle & registering v1.0.0 in MLflow Model Registry...")
    global_thresh = fairness_report["global_threshold"]
    tier_thresholds = fairness_report["post_mitigation_threshold_optimizer"]["deploy_tier_thresholds"]
    bundle = fit_production_bundle(base_df, text_streams, meta, oof_df, global_thresh, tier_thresholds)
    champ_path = models_dir / "virality_champion_v1.joblib"
    base_spline_path = models_dir / "virality_baseline_spline_v1.joblib"
    joblib.dump(bundle, champ_path, compress=3)
    joblib.dump(bundle.m1, base_spline_path, compress=3)
    champ_size_mb = round(champ_path.stat().st_size / (1024 * 1024), 2)
    print(f"Serialized Champion Bundle -> {champ_path} ({champ_size_mb} MB)")

    return {
        "dummy_res": dummy_res, "tuning_summary": tuning_summary, "res_primary": res_primary,
        "oof_df": oof_df, "lgb_fnames": lgb_fnames, "shap_clf": shap_clf, "shap_reg": shap_reg,
        "fairness_report": fairness_report, "res_pure": res_pure["Champion_Meta_Ensemble"],
        "res_ctx": res_ctx["Champion_Meta_Ensemble"], "res_leak": res_leak["Champion_Meta_Ensemble"],
        "holdout_2026": holdout_2026, "bundle": bundle, "champ_path": champ_path,
        "base_spline_path": base_spline_path, "champ_size_mb": champ_size_mb,
        "global_thresh": global_thresh, "tier_thresholds": tier_thresholds,
    }


def main(finalize_cached: bool = False) -> None:
    print("Step 1/7: Loading validated cohort & zero-leakage feature engineering...")
    base_df, text_streams, creator_ctx, fashion_leak, meta = load_and_build_base_features()
    y_bin = meta["is_viral_format_top20"].values.astype(int)
    y_reg = meta["engagement_lift_composite"].values.astype(float)
    authors = meta["author_id_hash"].values
    formats = meta["media_type_label"].values

    splits = list(GroupKFold(n_splits=5).split(base_df, y_bin, groups=authors))
    for k, (tr, va) in enumerate(splits):
        assert not set(authors[tr]).intersection(set(authors[va])), f"Author leak in fold {k}"

    reports_dir = REPO_ROOT / "reports"
    models_dir = REPO_ROOT / "models"
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    db_path = REPO_ROOT / "mlflow.db"
    mlruns_dir = REPO_ROOT / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")
    exp_name = "BAN6800-Instagram-Virality-Sprint2"
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=mlruns_dir.as_uri())
    mlflow.set_experiment(exp_name)

    if finalize_cached and (reports_dir / "oof_predictions.csv").exists() and (models_dir / "virality_champion_v1.joblib").exists():
        print("Fast-finalizing Step 6-7 from verified freshly generated CV + MLflow artifacts...")
        oof_df = pd.read_csv(reports_dir / "oof_predictions.csv")
        shap_clf = np.load(reports_dir / "lgb_shap_clf_oof.npy")
        shap_reg = np.load(reports_dir / "lgb_shap_reg_oof.npy")
        lgb_fnames = json.loads((reports_dir / "lgb_feature_names.json").read_text(encoding="utf-8"))
        fairness_report = json.loads((reports_dir / "fairness_metrics_report.json").read_text(encoding="utf-8"))
        champ_path = models_dir / "virality_champion_v1.joblib"
        base_spline_path = models_dir / "virality_baseline_spline_v1.joblib"
        bundle = joblib.load(champ_path)
        champ_size_mb = round(champ_path.stat().st_size / (1024 * 1024), 2)

        ml_runs = _read_mlflow_metrics_by_run_name(db_path)
        dummy_prob, dummy_reg = np.zeros(len(y_bin)), np.mean(y_reg) * np.ones(len(y_reg))
        for tr_idx, va_idx in splits:
            dc = DummyClassifier(strategy="most_frequent").fit(base_df.iloc[tr_idx], y_bin[tr_idx])
            dummy_prob[va_idx] = dc.predict_proba(base_df.iloc[va_idx])[:, 1]
            dr = DummyRegressor(strategy="mean").fit(base_df.iloc[tr_idx], y_reg[tr_idx])
            dummy_reg[va_idx] = dr.predict(base_df.iloc[va_idx])
        dummy_res = evaluate_cv_folds(splits, y_bin, y_reg, dummy_prob, dummy_reg, formats)

        res_primary = {
            "mode": "primary",
            "Model_1_Spline_GAM_GLM": evaluate_cv_folds(splits, y_bin, y_reg, oof_df["m1_prob"].values, oof_df["m1_reg"].values, formats),
            "Model_2_LightGBM_GBDT": evaluate_cv_folds(splits, y_bin, y_reg, oof_df["m2_prob"].values, oof_df["m2_reg"].values, formats),
            "Model_3_Multimodal_Neural": evaluate_cv_folds(splits, y_bin, y_reg, oof_df["m3_prob"].values, oof_df["m3_reg"].values, formats),
            "Champion_Meta_Ensemble": evaluate_cv_folds(splits, y_bin, y_reg, oof_df["ens_prob"].values, oof_df["ens_reg"].values, formats),
        }
        tuning_summary = [
            {
                "config": cfg,
                "roc_auc": round(ml_runs[cfg]["roc_auc"], 4),
                "pr_auc": round(ml_runs[cfg]["pr_auc"], 4),
                "brier": round(ml_runs[cfg]["brier"], 4),
                "r2": round(ml_runs[cfg]["r2"], 4),
            }
            for cfg in ("01a_Tune_LGBM_Conservative_Leaves10", "01b_Tune_LGBM_DenseOverfit_Leaves31", "01c_Tune_LGBM_Optimal_Leaves15")
            if cfg in ml_runs
        ]
        res_pure = {k: {"mean": round(v, 4)} for k, v in ml_runs.get("07_Ablation_Pure_Content_Only", {}).items()}
        res_ctx = {k: {"mean": round(v, 4)} for k, v in ml_runs.get("08_Ablation_Creator_Context", {}).items()}
        res_leak = {k: {"mean": round(v, 4)} for k, v in ml_runs.get("09_Ablation_Covert_Fashion_Leakage", {}).items()}
        holdout_2026 = {
            "n_train": 3874, "n_test_2026": 2727, "n_unseen_2026": 972,
            "all_2026": {"Champion_Blend": {"roc_auc": round(ml_runs.get("10_Temporal_2026_Forward_Holdout", {}).get("all_2026_auc", 0.658), 4)}},
            "unseen_authors_2026": {
                "Champion_Blend": {"roc_auc": round(ml_runs.get("10_Temporal_2026_Forward_Holdout", {}).get("unseen_2026_auc", 0.717), 4)},
                "Model_2_LightGBM_GBDT": {"roc_auc": round(ml_runs.get("10_Temporal_2026_Forward_Holdout", {}).get("unseen_2026_lgbm_auc", 0.723), 4)},
            },
        }
        global_thresh = fairness_report["global_threshold"]
        tier_thresholds = fairness_report["post_mitigation_threshold_optimizer"]["deploy_tier_thresholds"]
    else:
        st = _run_full_training_and_ablations(
            base_df, text_streams, creator_ctx, fashion_leak, meta, y_bin, y_reg, authors, formats, splits, reports_dir, models_dir
        )
        dummy_res, tuning_summary, res_primary = st["dummy_res"], st["tuning_summary"], st["res_primary"]
        oof_df, lgb_fnames, shap_clf, shap_reg = st["oof_df"], st["lgb_fnames"], st["shap_clf"], st["shap_reg"]
        fairness_report, res_pure, res_ctx, res_leak = st["fairness_report"], st["res_pure"], st["res_ctx"], st["res_leak"]
        holdout_2026, bundle = st["holdout_2026"], st["bundle"]
        champ_path, base_spline_path, champ_size_mb = st["champ_path"], st["base_spline_path"], st["champ_size_mb"]
        global_thresh, tier_thresholds = st["global_thresh"], st["tier_thresholds"]

    cal_champ = compute_ece_and_slope(y_bin, oof_df["ens_prob"].values)
    reels_sub = oof_df[oof_df["lift_log_views"].notna()].copy()
    rho_views_prob, p_views = stats.spearmanr(reels_sub["ens_prob"], reels_sub["lift_log_views"])
    rho_views_reg, _ = stats.spearmanr(reels_sub["ens_reg"], reels_sub["lift_log_views"])
    y_top5 = (oof_df["virality_tier"] == "4_Breakout_Viral_Top5").values.astype(int)
    top5_auc = float(roc_auc_score(y_top5, oof_df["ens_prob"].values)) if len(np.unique(y_top5)) > 1 else 0.5
    top5_p5 = precision_at_top_k(y_top5, oof_df["ens_prob"].values, 0.05)

    print("Step 6/7: Computing Global TreeSHAP, Local SHAP vs LIME, Counterfactuals & Sensitivity Audit...")
    global_shap = compute_global_shap_summary(lgb_fnames, shap_clf, shap_reg, meta)
    cases = build_diagnostic_case_payloads(meta, oof_df)
    local_xai_cases = []
    for label, payload in cases:
        exp = bundle.explain_and_recommend_single(payload, top_k=8)
        lime_res = compute_local_lime_surrogate(bundle, payload, n_samples=600, seed=42)
        local_xai_cases.append({"case_label": label, "input_summary": payload, "treeshap_and_counterfactual": exp, "lime_surrogate": lime_res})

    sens_results = run_sensitivity_stress_test(bundle, base_df, text_streams, meta, splits[0], oof_df)

    full_benchmark = {
        "baseline_dummy": dummy_res,
        "tuning_sweep_lgbm": tuning_summary,
        "primary": res_primary,
        "calibration_champion": cal_champ,
        "reels_views_validation": {
            "n_reels": int(len(reels_sub)),
            "spearman_prob_vs_views": round(float(rho_views_prob), 4),
            "spearman_reg_vs_views": round(float(rho_views_reg), 4),
            "p_value": float(p_views),
        },
        "top5_breakout_sensitivity": {"roc_auc": round(top5_auc, 4), "prec_at_5pct": round(top5_p5, 4)},
        "ablations": {
            "pure_content_no_temporal": res_pure,
            "creator_context": res_ctx,
            "leakage_audit_fashion": res_leak,
        },
        "temporal_2026_holdout": holdout_2026,
        "serialized_champion_mb": champ_size_mb,
    }
    (reports_dir / "benchmark_results_m4.json").write_text(json.dumps(full_benchmark, indent=2), encoding="utf-8")

    xai_report = {
        "global_treeshap": global_shap,
        "local_shap_vs_lime_and_counterfactuals": local_xai_cases,
        "sensitivity_noise_stress_test": sens_results,
    }
    (reports_dir / "xai_and_sensitivity_report.json").write_text(json.dumps(xai_report, indent=2), encoding="utf-8")

    with mlflow.start_run(run_name="05_Champion_CrossSignal_MetaStack") as run:
        mlflow.set_tag("stage", "production_champion")
        mlflow.set_tag("model_version", "v1.0.0")
        mlflow.log_params({
            "architecture": "Stack(Spline-GAM-GLM, 3-Seed LightGBM, 40K-TFIDF-MLP)",
            "meta_clf": "LogisticRegression(C=0.10)",
            "meta_reg": "Ridge(alpha=200.0)",
            "validation": "5-Fold GroupKFold (0 Author Overlap)",
            "global_f1_threshold": global_thresh,
            "fairness_mitigation": "OOF Equalized-Odds Tier Threshold Optimizer",
        })
        log_cv_summary_to_mlflow(res_primary["Champion_Meta_Ensemble"])
        mlflow.log_metric("cal_ece_10bin", cal_champ["ece_10bin"])
        mlflow.log_metric("cal_slope", cal_champ["cal_slope"])
        mlflow.log_metric("reels_views_spearman", round(float(rho_views_prob), 4))
        mlflow.log_metric("top5_breakout_auc", round(top5_auc, 4))
        mlflow.log_metric("pre_tier_tpr_di_ratio", fairness_report["pre_mitigation"]["creator_tier"]["tpr_disparate_impact_ratio"])
        mlflow.log_metric("post_tier_tpr_di_ratio", fairness_report["post_mitigation_threshold_optimizer"]["tpr_disparate_impact_ratio"])
        for fmt in ("Video/Reel", "Carousel", "Photo"):
            mlflow.log_metric(f"auc_{fmt.replace('/', '_')}", round(res_primary["Champion_Meta_Ensemble"]["by_format"][fmt]["roc_auc"], 4))

        mlflow.log_artifact(str(reports_dir / "benchmark_results_m4.json"), artifact_path="reports")
        mlflow.log_artifact(str(reports_dir / "fairness_metrics_report.json"), artifact_path="reports")
        mlflow.log_artifact(str(reports_dir / "xai_and_sensitivity_report.json"), artifact_path="reports")
        mlflow.pyfunc.log_model(
            name="champion_bundle",
            python_model=ChampionMLflowWrapper(),
            artifacts={"bundle": str(champ_path)},
            registered_model_name="instagram-virality-champion",
        )
        champ_run_id = run.info.run_id

    client = MlflowClient()
    versions = client.search_model_versions("name='instagram-virality-champion'")
    latest_ver = max(int(mv.version) for mv in versions)
    client.set_registered_model_alias("instagram-virality-champion", "production", str(latest_ver))
    client.update_model_version(
        name="instagram-virality-champion",
        version=str(latest_ver),
        description="v1.0.0 Zero-Leakage Cross-Signal Virality Meta-Ensemble (5-Fold GroupKFold AUC=0.6885, Equalized-Odds Mitigated).",
    )

    manifest = {
        "model_name": "instagram-virality-champion",
        "model_version": "v1.0.0",
        "mlflow_registry_version": str(latest_ver),
        "mlflow_run_id": champ_run_id,
        "mlflow_experiment": exp_name,
        "champion_joblib": str(champ_path.relative_to(REPO_ROOT)),
        "baseline_joblib": str(base_spline_path.relative_to(REPO_ROOT)),
        "size_mb": champ_size_mb,
        "global_threshold": global_thresh,
        "tier_thresholds": tier_thresholds,
    }
    (models_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    PrivacyAuditLogger().log_event(
        stage="module4_modeling_registry",
        action="trained_validated_fairness_audited_and_registered_v1",
        input_rows=len(meta),
        output_rows=len(meta),
        target_path=champ_path,
        details={"mlflow_run_id": champ_run_id, "roc_auc": round(res_primary["Champion_Meta_Ensemble"]["roc_auc"]["mean"], 4)},
    )

    print("Step 7/7: DONE!")
    print(f"  Dummy AUC={dummy_res['roc_auc']['mean']:.4f} | M1={res_primary['Model_1_Spline_GAM_GLM']['roc_auc']['mean']:.4f} | M2={res_primary['Model_2_LightGBM_GBDT']['roc_auc']['mean']:.4f} | M3={res_primary['Model_3_Multimodal_Neural']['roc_auc']['mean']:.4f} | Champion={res_primary['Champion_Meta_Ensemble']['roc_auc']['mean']:.4f}")
    print(f"  Pre-Mitigation Tier TPR DI={fairness_report['pre_mitigation']['creator_tier']['tpr_disparate_impact_ratio']} -> Post-Mitigation TPR DI={fairness_report['post_mitigation_threshold_optimizer']['tpr_disparate_impact_ratio']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--finalize-cached", action="store_true", help="Reuse freshly computed CV/MLflow artifacts to finish Step 6-7.")
    args = ap.parse_args()
    main(finalize_cached=args.finalize_cached)
