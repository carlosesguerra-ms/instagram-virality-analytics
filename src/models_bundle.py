"""Module 4 (Sprint 2): Core Predictive Models, Deployable Champion Bundle & Counterfactuals."""
import copy
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import hstack
from scipy.special import expit, logit
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from features_modeling import (
    FoldSafeMultimodalExtractor,
    SPLINE_CANDIDATE_COLS,
    build_single_request_features,
    compute_oof_target_encoding,
)


def precision_at_top_k(y_true: np.ndarray, y_score: np.ndarray, frac: float = 0.20) -> float:
    k = max(1, int(round(len(y_true) * frac)))
    top_idx = np.argsort(y_score)[::-1][:k]
    return float(np.mean(np.asarray(y_true)[top_idx]))


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.205, -1.0
    for t in np.linspace(0.10, 0.55, 91):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def compute_all_metrics(
    y_bin: np.ndarray,
    y_reg: np.ndarray,
    p_prob: np.ndarray,
    y_pred_reg: np.ndarray,
    thresh: Optional[float] = None,
) -> Dict[str, float]:
    if thresh is None:
        thresh = find_best_f1_threshold(y_bin, p_prob)
    y_hat = (p_prob >= thresh).astype(int)
    rho_val = float(stats.spearmanr(y_reg, y_pred_reg).statistic) if np.std(y_pred_reg) > 1e-12 else 0.0
    return {
        "roc_auc": float(roc_auc_score(y_bin, p_prob)) if len(np.unique(y_bin)) > 1 else 0.5,
        "pr_auc": float(average_precision_score(y_bin, p_prob)) if len(np.unique(y_bin)) > 1 else float(np.mean(y_bin)),
        "accuracy": float(np.mean(y_hat == y_bin)),
        "precision": float(precision_score(y_bin, y_hat, zero_division=0)),
        "recall": float(recall_score(y_bin, y_hat, zero_division=0)),
        "f1": float(f1_score(y_bin, y_hat, zero_division=0)),
        "prec_top20": precision_at_top_k(y_bin, p_prob, 0.20),
        "brier": float(brier_score_loss(y_bin, np.clip(p_prob, 1e-6, 1 - 1e-6))),
        "spearman_rho": 0.0 if np.isnan(rho_val) else rho_val,
        "rmse": float(root_mean_squared_error(y_reg, y_pred_reg)),
        "r2": float(r2_score(y_reg, y_pred_reg)),
        "threshold": float(thresh),
    }


def evaluate_cv_folds(
    splits: List[Tuple[np.ndarray, np.ndarray]],
    y_bin: np.ndarray,
    y_reg: np.ndarray,
    oof_prob: np.ndarray,
    oof_reg: np.ndarray,
    formats: np.ndarray,
) -> Dict[str, Any]:
    fold_metrics = []
    for tr_idx, va_idx in splits:
        t_k = find_best_f1_threshold(y_bin[tr_idx], oof_prob[tr_idx])
        fold_metrics.append(compute_all_metrics(y_bin[va_idx], y_reg[va_idx], oof_prob[va_idx], oof_reg[va_idx], thresh=t_k))

    summary: Dict[str, Any] = {}
    for key in ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1", "prec_top20", "brier", "spearman_rho", "rmse", "r2"]:
        vals = [fm[key] for fm in fold_metrics]
        summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "folds": vals}

    t_global = find_best_f1_threshold(y_bin, oof_prob)
    summary["pooled_overall"] = compute_all_metrics(y_bin, y_reg, oof_prob, oof_reg, thresh=t_global)
    by_fmt: Dict[str, Any] = {}
    for fmt in ["Video/Reel", "Carousel", "Photo"]:
        mask = formats == fmt
        t_f = find_best_f1_threshold(y_bin[mask], oof_prob[mask])
        by_fmt[fmt] = compute_all_metrics(y_bin[mask], y_reg[mask], oof_prob[mask], oof_reg[mask], thresh=t_f)
    summary["by_format"] = by_fmt
    return summary


# ---------------------------------------------------------------------------
# MODEL 1: INTERPRETABLE REGULARIZED SPLINE-GAM GLM
# ---------------------------------------------------------------------------
def fit_predict_model1_spline_glm(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    y_bin_tr: np.ndarray,
    y_reg_tr: np.ndarray,
    cat_cols: List[str],
    num_cols: List[str],
    spline_cols: List[str],
):
    valid_spline = [c for c in spline_cols if c in num_cols]
    non_spline_num = [c for c in num_cols if c not in valid_spline]

    transformers = [
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=15, sparse_output=False), cat_cols),
        ("num", StandardScaler(), non_spline_num),
    ]
    if valid_spline:
        transformers.append((
            "spline",
            Pipeline([("scaler", StandardScaler()), ("spl", SplineTransformer(n_knots=5, degree=3, include_bias=False))]),
            valid_spline,
        ))
    pre = ColumnTransformer(transformers, remainder="drop")
    Z_tr = pre.fit_transform(X_tr)
    Z_va = pre.transform(X_va)

    clf = LogisticRegression(C=0.04, max_iter=1000, solver="lbfgs")
    clf.fit(Z_tr, y_bin_tr)
    p_va = clf.predict_proba(Z_va)[:, 1]

    reg = HuberRegressor(alpha=80.0, epsilon=1.5, max_iter=500)
    reg.fit(Z_tr, y_reg_tr)
    r_va = reg.predict(Z_va)
    return p_va, r_va, pre, clf, reg


# ---------------------------------------------------------------------------
# MODEL 2: REGULARIZED 3-SEED LIGHTGBM GBDT + TREESHAP
# ---------------------------------------------------------------------------
DEFAULT_LGBM_CLF_PARAMS: Dict[str, Any] = dict(
    objective="binary",
    n_estimators=260,
    learning_rate=0.025,
    num_leaves=15,
    max_depth=4,
    min_child_samples=55,
    subsample=0.80,
    subsample_freq=1,
    colsample_bytree=0.55,
    reg_alpha=3.0,
    reg_lambda=12.0,
    cat_smooth=25.0,
    verbose=-1,
    n_jobs=-1,
)

DEFAULT_LGBM_REG_PARAMS: Dict[str, Any] = dict(
    objective="huber",
    alpha=1.35,
    n_estimators=260,
    learning_rate=0.025,
    num_leaves=15,
    max_depth=4,
    min_child_samples=55,
    subsample=0.80,
    subsample_freq=1,
    colsample_bytree=0.55,
    reg_alpha=3.0,
    reg_lambda=12.0,
    cat_smooth=25.0,
    verbose=-1,
    n_jobs=-1,
)


def fit_predict_model2_lgbm(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    y_bin_tr: np.ndarray,
    y_reg_tr: np.ndarray,
    cat_cols: List[str],
    groups_tr: np.ndarray,
    return_shap: bool = True,
    clf_overrides: Optional[Dict[str, Any]] = None,
    reg_overrides: Optional[Dict[str, Any]] = None,
    sample_weight: Optional[np.ndarray] = None,
    seeds: Tuple[int, ...] = (42, 102, 202),
):
    te_cols = [c for c in ["fmt_x_goal_x_overlay", "fmt_x_cat", "image_subcategory", "mood", "language_grp"] if c in X_tr.columns]
    te_tr, te_va, te_maps = compute_oof_target_encoding(X_tr, X_va, y_bin_tr, y_reg_tr, te_cols, groups_tr, smoothing=35.0)

    L_tr = pd.concat([X_tr.reset_index(drop=True), te_tr.reset_index(drop=True)], axis=1)
    L_va = pd.concat([X_va.reset_index(drop=True), te_va.reset_index(drop=True)], axis=1)

    cat_categories: Dict[str, List[str]] = {}
    for c in cat_cols:
        cats = list(pd.Categorical(L_tr[c]).categories)
        cat_categories[c] = cats
        L_tr[c] = pd.Categorical(L_tr[c], categories=cats)
        L_va[c] = pd.Categorical(L_va[c], categories=cats)

    base_clf = dict(DEFAULT_LGBM_CLF_PARAMS, **(clf_overrides or {}))
    base_reg = dict(DEFAULT_LGBM_REG_PARAMS, **(reg_overrides or {}))

    p_preds, r_preds, clfs, regs = [], [], [], []
    shap_clf_sum, shap_reg_sum = None, None
    for sd in seeds:
        clf = lgb.LGBMClassifier(**dict(base_clf, random_state=sd))
        clf.fit(L_tr, y_bin_tr, sample_weight=sample_weight)
        p_preds.append(clf.predict_proba(L_va)[:, 1])
        clfs.append(clf)

        reg = lgb.LGBMRegressor(**dict(base_reg, random_state=sd))
        reg.fit(L_tr, y_reg_tr, sample_weight=sample_weight)
        r_preds.append(reg.predict(L_va))
        regs.append(reg)

        if return_shap:
            sc = clf.booster_.predict(L_va, pred_contrib=True)[:, :-1]
            sr = reg.booster_.predict(L_va, pred_contrib=True)[:, :-1]
            shap_clf_sum = sc if shap_clf_sum is None else (shap_clf_sum + sc)
            shap_reg_sum = sr if shap_reg_sum is None else (shap_reg_sum + sr)

    p_va = np.mean(p_preds, axis=0)
    r_va = np.mean(r_preds, axis=0)
    shap_clf = (shap_clf_sum / len(seeds)) if return_shap else None
    shap_reg = (shap_reg_sum / len(seeds)) if return_shap else None
    artifacts = {"clfs": clfs, "regs": regs, "te_maps": te_maps, "cat_categories": cat_categories, "feature_names": list(L_tr.columns)}
    return p_va, r_va, list(L_tr.columns), shap_clf, shap_reg, artifacts


# ---------------------------------------------------------------------------
# MODEL 3: MULTIMODAL 40K-TFIDF SEMANTIC TOWERS + MLP FUSION NETWORK
# ---------------------------------------------------------------------------
def _fit_stream_vectorizers(tr_texts: np.ndarray, stream_name: str):
    if stream_name == "caption":
        vw = TfidfVectorizer(max_features=12000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
        vc = TfidfVectorizer(max_features=10000, min_df=5, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        X = hstack([vw.fit_transform(tr_texts), vc.fit_transform(tr_texts)]).tocsr()
        return X, (vw, vc)
    if stream_name == "image_desc":
        vw = TfidfVectorizer(max_features=10000, min_df=3, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        return vw.fit_transform(tr_texts).tocsr(), (vw,)
    vw = TfidfVectorizer(max_features=8000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    return vw.fit_transform(tr_texts).tocsr(), (vw,)


def _transform_stream_vectorizers(vecs: Tuple[Any, ...], texts: np.ndarray):
    if len(vecs) == 2:
        return hstack([vecs[0].transform(texts), vecs[1].transform(texts)]).tocsr()
    return vecs[0].transform(texts).tocsr()


def _add_cross_modal_sem_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sem_cap_img_diff"] = out["sem_caption_logit"] - out["sem_image_desc_logit"]
    out["sem_cap_img_prod"] = out["sem_caption_logit"] * out["sem_image_desc_logit"]
    out["sem_mean_logit"] = (out["sem_caption_logit"] + out["sem_image_desc_logit"] + out["sem_hashtags_logit"]) / 3.0
    out["sem_mean_lift"] = (out["sem_caption_lift"] + out["sem_image_desc_lift"] + out["sem_hashtags_lift"]) / 3.0
    return out


def build_multimodal_semantic_towers(
    text_tr: Dict[str, np.ndarray],
    text_va: Dict[str, np.ndarray],
    y_bin_tr: np.ndarray,
    y_reg_tr: np.ndarray,
    groups_tr: np.ndarray,
):
    inner_splits = list(GroupKFold(n_splits=5).split(np.zeros(len(y_bin_tr)), y_bin_tr, groups=groups_tr))
    tr_feats, va_feats, fitted_towers = {}, {}, {}

    for sname in ["caption", "image_desc", "hashtags"]:
        oof_b = np.zeros(len(y_bin_tr), dtype=float)
        oof_r = np.zeros(len(y_reg_tr), dtype=float)
        for itr, iva in inner_splits:
            Xi_tr, vecs_i = _fit_stream_vectorizers(text_tr[sname][itr], sname)
            Xi_va = _transform_stream_vectorizers(vecs_i, text_tr[sname][iva])
            c_in = LogisticRegression(C=0.35, max_iter=500, solver="lbfgs").fit(Xi_tr, y_bin_tr[itr])
            oof_b[iva] = logit(np.clip(c_in.predict_proba(Xi_va)[:, 1], 1e-5, 1 - 1e-5))
            r_in = Ridge(alpha=18.0).fit(Xi_tr, y_reg_tr[itr])
            oof_r[iva] = r_in.predict(Xi_va)

        Xf_tr, vecs_f = _fit_stream_vectorizers(text_tr[sname], sname)
        Xf_va = _transform_stream_vectorizers(vecs_f, text_va[sname])
        c_full = LogisticRegression(C=0.35, max_iter=500, solver="lbfgs").fit(Xf_tr, y_bin_tr)
        r_full = Ridge(alpha=18.0).fit(Xf_tr, y_reg_tr)

        tr_feats[f"sem_{sname}_logit"] = oof_b
        va_feats[f"sem_{sname}_logit"] = logit(np.clip(c_full.predict_proba(Xf_va)[:, 1], 1e-5, 1 - 1e-5))
        tr_feats[f"sem_{sname}_lift"] = oof_r
        va_feats[f"sem_{sname}_lift"] = r_full.predict(Xf_va)
        fitted_towers[sname] = {"vecs": vecs_f, "clf": c_full, "reg": r_full}

    return _add_cross_modal_sem_features(pd.DataFrame(tr_feats)), _add_cross_modal_sem_features(pd.DataFrame(va_feats)), fitted_towers


def fit_predict_model3_multimodal_neural(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    text_tr: Dict[str, np.ndarray],
    text_va: Dict[str, np.ndarray],
    y_bin_tr: np.ndarray,
    y_reg_tr: np.ndarray,
    cat_cols: List[str],
    num_cols: List[str],
    groups_tr: np.ndarray,
    seeds: Tuple[int, ...] = (11, 22, 33, 44, 55),
):
    sem_tr, sem_va, fitted_towers = build_multimodal_semantic_towers(text_tr, text_va, y_bin_tr, y_reg_tr, groups_tr)
    F_tr = pd.concat([X_tr.reset_index(drop=True), sem_tr.reset_index(drop=True)], axis=1)
    F_va = pd.concat([X_va.reset_index(drop=True), sem_va.reset_index(drop=True)], axis=1)
    all_num = num_cols + list(sem_tr.columns)

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=15, sparse_output=False), cat_cols),
        ("num", StandardScaler(), all_num),
    ], remainder="drop")
    Z_tr = np.clip(pre.fit_transform(F_tr), -6.0, 6.0)
    Z_va = np.clip(pre.transform(F_va), -6.0, 6.0)

    p_preds, r_preds, mlps_c, mlps_r = [], [], [], []
    for sd in seeds:
        mc = MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", alpha=3.5, batch_size=128,
            learning_rate_init=0.0015, max_iter=80, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=8, random_state=sd,
        ).fit(Z_tr, y_bin_tr)
        p_preds.append(mc.predict_proba(Z_va)[:, 1])
        mlps_c.append(mc)

        mr = MLPRegressor(
            hidden_layer_sizes=(64, 32), activation="relu", alpha=5.0, batch_size=128,
            learning_rate_init=0.0015, max_iter=80, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=8, random_state=sd,
        ).fit(Z_tr, y_reg_tr)
        r_preds.append(mr.predict(Z_va))
        mlps_r.append(mr)

    artifacts = {"fitted_towers": fitted_towers, "pre": pre, "mlps_c": mlps_c, "mlps_r": mlps_r}
    return np.mean(p_preds, axis=0), np.mean(r_preds, axis=0), sem_va, artifacts


# ---------------------------------------------------------------------------
# DEPLOYABLE CHAMPION BUNDLE (SINGLE-REQUEST INFERENCE + TREESHAP + COUNTERFACTUALS)
# ---------------------------------------------------------------------------
class ViralityChampionBundle:
    """Serialized production artifact wrapping M1, M2, M3, Meta-Stacker, TreeSHAP & Tier Fairness."""

    def __init__(
        self,
        mm_extractor: FoldSafeMultimodalExtractor,
        cat_cols: List[str],
        num_cols: List[str],
        m1_bundle: Dict[str, Any],
        m2_bundle: Dict[str, Any],
        m3_bundle: Dict[str, Any],
        meta_bundle: Dict[str, Any],
        global_threshold: float,
        tier_thresholds: Dict[str, float],
        feature_medians: Dict[str, float],
        version: str = "v1.0.0",
    ):
        self.mm_extractor = mm_extractor
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.m1 = m1_bundle
        self.m2 = m2_bundle
        self.m3 = m3_bundle
        self.meta = meta_bundle
        self.global_threshold = float(global_threshold)
        self.tier_thresholds = dict(tier_thresholds)
        self.feature_medians = dict(feature_medians)
        self.version = version

    def _transform_semantic_towers(self, text_streams: Dict[str, np.ndarray]) -> pd.DataFrame:
        feats = {}
        for sname in ["caption", "image_desc", "hashtags"]:
            tw = self.m3["fitted_towers"][sname]
            X = _transform_stream_vectorizers(tw["vecs"], text_streams[sname])
            feats[f"sem_{sname}_logit"] = logit(np.clip(tw["clf"].predict_proba(X)[:, 1], 1e-5, 1 - 1e-5))
            feats[f"sem_{sname}_lift"] = tw["reg"].predict(X)
        return _add_cross_modal_sem_features(pd.DataFrame(feats))

    def _prepare_lgbm_frame(self, X_full: pd.DataFrame) -> pd.DataFrame:
        te_maps = self.m2["te_maps"]
        te_cols = list(te_maps["cols"].keys())
        te_df = pd.DataFrame(index=X_full.index)
        for col in te_cols:
            te_df[f"te_bin_{col}"] = X_full[col].map(te_maps["cols"][col]["bin"]).fillna(te_maps["prior_bin"]).values
            te_df[f"te_reg_{col}"] = X_full[col].map(te_maps["cols"][col]["reg"]).fillna(te_maps["prior_reg"]).values
        L = pd.concat([X_full.reset_index(drop=True), te_df.reset_index(drop=True)], axis=1)
        for c, cats in self.m2["cat_categories"].items():
            L[c] = pd.Categorical(L[c], categories=cats)
        return L[self.m2["feature_names"]]

    def _safe_transform_m1_fallback(self, X_full: pd.DataFrame) -> np.ndarray:
        """Version-independent ColumnTransformer fallback immune to sklearn SplineTransformer pickle drift."""
        pre1 = self.m1["pre"]
        parts = []
        for name, _tr, cols in pre1.transformers_:
            if name == "remainder":
                continue
            tr_fit = pre1.named_transformers_[name]
            if name == "spline":
                scaler = tr_fit.named_steps["scaler"]
                spl = tr_fit.named_steps["spl"]
                Xs = scaler.transform(X_full[cols])
                blocks = []
                for i, bs in enumerate(spl.bsplines_):
                    xmin, xmax = bs.t[bs.k], bs.t[-bs.k - 1]
                    xc = np.clip(Xs[:, i], xmin, xmax)
                    val = bs(xc)
                    if not spl.include_bias:
                        val = val[:, :-1]
                    blocks.append(val)
                parts.append(np.hstack(blocks))
            else:
                z = tr_fit.transform(X_full[cols])
                if hasattr(z, "toarray"):
                    z = z.toarray()
                parts.append(np.asarray(z))
        return np.hstack(parts)

    def _transform_m1(self, X_full: pd.DataFrame) -> np.ndarray:
        try:
            z = self.m1["pre"].transform(X_full)
            return z.toarray() if hasattr(z, "toarray") else np.asarray(z)
        except AttributeError:
            return self._safe_transform_m1_fallback(X_full)

    def predict_batch(
        self,
        base_df: pd.DataFrame,
        text_streams: Dict[str, np.ndarray],
        authors: Optional[np.ndarray] = None,
        posted_at: Optional[np.ndarray] = None,
        codes: Optional[np.ndarray] = None,
        compute_shap: bool = False,
    ) -> Dict[str, Any]:
        mm = self.mm_extractor.transform(
            text_streams,
            authors_sub=authors,
            posted_at_sub=posted_at,
            codes_sub=codes,
            include_novelty=True,
        )
        X_full = pd.concat([base_df.reset_index(drop=True), mm.reset_index(drop=True)], axis=1)

        Z1 = self._transform_m1(X_full)
        p1 = self.m1["clf"].predict_proba(Z1)[:, 1]
        r1 = self.m1["reg"].predict(Z1)

        L2 = self._prepare_lgbm_frame(X_full)
        p2 = np.mean([c.predict_proba(L2)[:, 1] for c in self.m2["clfs"]], axis=0)
        r2 = np.mean([r.predict(L2) for r in self.m2["regs"]], axis=0)

        shap_clf = None
        if compute_shap:
            shap_clf = np.mean([c.booster_.predict(L2, pred_contrib=True)[:, :-1] for c in self.m2["clfs"]], axis=0)

        sem_df = self._transform_semantic_towers(text_streams)
        F3 = pd.concat([X_full.reset_index(drop=True), sem_df.reset_index(drop=True)], axis=1)
        Z3 = np.clip(self.m3["pre"].transform(F3), -6.0, 6.0)
        p3 = np.mean([c.predict_proba(Z3)[:, 1] for c in self.m3["mlps_c"]], axis=0)
        r3 = np.mean([r.predict(Z3) for r in self.m3["mlps_r"]], axis=0)

        eps = 1e-5
        meta_mat = np.column_stack([
            logit(np.clip(p1, eps, 1 - eps)),
            logit(np.clip(p2, eps, 1 - eps)),
            logit(np.clip(p3, eps, 1 - eps)),
            r1, r2, r3,
        ])
        M_scaled = self.meta["scaler"].transform(meta_mat)
        ens_prob = self.meta["clf"].predict_proba(M_scaled)[:, 1]
        ens_reg = self.meta["reg"].predict(M_scaled)
        return {
            "m1_prob": p1, "m2_prob": p2, "m3_prob": p3, "ens_prob": ens_prob,
            "m1_reg": r1, "m2_reg": r2, "m3_reg": r3, "ens_reg": ens_reg,
            "shap_clf": shap_clf, "lgb_features": self.m2["feature_names"],
        }

    def explain_and_recommend_single(self, payload: Dict[str, Any], top_k: int = 8) -> Dict[str, Any]:
        """Score 1 incoming API payload, extract exact TreeSHAP drivers, apply fairness threshold & counterfactuals."""
        base_df, text_streams = build_single_request_features(payload)
        res = self.predict_batch(base_df, text_streams, compute_shap=True)
        prob = float(res["ens_prob"][0])
        lift = float(res["ens_reg"][0])

        tier = str(payload.get("creator_tier", "Micro (10K-100K)"))
        fair_thresh = float(self.tier_thresholds.get(tier, self.global_threshold))
        raw_viral = bool(prob >= self.global_threshold)
        mitigated_viral = bool(prob >= fair_thresh)

        sv = res["shap_clf"][0]
        fnames = res["lgb_features"]
        order = np.argsort(np.abs(sv))[::-1][:top_k]
        top_drivers = [
            {"feature": fnames[idx], "shap_log_odds": round(float(sv[idx]), 4), "direction": "positive" if sv[idx] >= 0 else "negative"}
            for idx in order
        ]

        # Actionable constrained counterfactual search across editable pre-publish levers
        edits_spec = [
            ("Enable On-Screen Text Hook", {"has_text_overlay": True}),
            ("Remove Conflicting Text Overlay on Aesthetic Creative", {"has_text_overlay": False}),
            ("Add Explicit Comment Invitation Question", {"caption": str(payload.get("caption", "")).strip() + " Which option would you pick? Drop a comment below!"}),
            ("Reframe Goal to Informational_Guide", {"sentimental_goal": "Informational_Guide", "mood": "informative", "mood_cluster": "Informational / Functional"}),
            ("Reframe Goal to Conversational_Hook", {"sentimental_goal": "Conversational_Hook", "mood": "friendly"}),
            ("Reframe Goal to Promotional_Conversion", {"sentimental_goal": "Promotional_Conversion", "mood": "informative"}),
            ("Repackage as Multi-Slide Carousel", {"media_type_label": "Carousel", "format_switched": True}),
            ("Joint Playbook: Carousel + Info Guide + Text Hook + Comment CTA", {
                "media_type_label": "Carousel", "sentimental_goal": "Informational_Guide", "mood": "informative",
                "has_text_overlay": True, "format_switched": True,
                "caption": str(payload.get("caption", "")).strip() + " 5 tips to bookmark — which one helps you most? Comment below!",
            }),
            ("Joint Aesthetic Rescue: Remove Overlay + Conversational Hook + Comment CTA", {
                "has_text_overlay": False, "sentimental_goal": "Conversational_Hook", "mood": "friendly", "format_switched": True,
                "caption": str(payload.get("caption", "")).strip() + " Which view do you prefer? Drop a comment below!",
            }),
        ]
        cf_results = []
        for action_label, delta_fields in edits_spec:
            cand = copy.deepcopy(payload)
            cand.update(delta_fields)
            c_df, c_ts = build_single_request_features(cand)
            c_prob = float(self.predict_batch(c_df, c_ts, compute_shap=False)["ens_prob"][0])
            dp = c_prob - prob
            if abs(dp) > 0.002:
                cf_results.append({
                    "action": action_label,
                    "new_probability": round(c_prob, 4),
                    "delta_probability": round(dp, 4),
                    "flips_to_viral": bool((not mitigated_viral) and (c_prob >= fair_thresh)),
                })
        cf_results.sort(key=lambda d: d["delta_probability"], reverse=True)

        reliability_note = (
            "Advisory Only (Unreliable Exogenous Reach Zone): Historical Macro/Mega ROC-AUC is 0.576-0.639."
            if tier in ("Macro (100K-1M)", "Mega (1M+)")
            else "Validated High-Precision Agency Zone (Nano/Micro ROC-AUC 0.721-0.742)."
        )
        return {
            "model_version": self.version,
            "viral_probability": round(prob, 4),
            "predicted_engagement_lift": round(lift, 4),
            "component_probabilities": {
                "m1_spline_gam": round(float(res["m1_prob"][0]), 4),
                "m2_lightgbm": round(float(res["m2_prob"][0]), 4),
                "m3_multimodal_mlp": round(float(res["m3_prob"][0]), 4),
            },
            "decision_global": raw_viral,
            "global_threshold": round(self.global_threshold, 4),
            "creator_tier": tier,
            "decision_fairness_mitigated": mitigated_viral,
            "tier_mitigated_threshold": round(fair_thresh, 4),
            "tier_reliability_warning": reliability_note,
            "top_local_treeshap_drivers": top_drivers,
            "counterfactual_recommendations": cf_results[:4],
        }


def fit_production_bundle(
    base_df: pd.DataFrame,
    text_streams: Dict[str, np.ndarray],
    meta: pd.DataFrame,
    oof_df: pd.DataFrame,
    global_thresh: float,
    tier_thresholds: Dict[str, float],
) -> ViralityChampionBundle:
    """Fit full 6,601-cohort deployable bundle using verified OOF meta-parameters & tier thresholds."""
    y_bin = meta["is_viral_format_top20"].values.astype(int)
    y_reg = meta["engagement_lift_composite"].values.astype(float)
    authors = meta["author_id_hash"].values
    posted_at = meta["posted_at"].values
    codes = meta["code"].values

    mm = FoldSafeMultimodalExtractor(n_svd_cap=16, n_svd_img=16, n_svd_tag=10, random_state=42).fit(text_streams)
    mm_full = mm.transform(text_streams, authors, posted_at, codes, include_novelty=True)
    X_full = pd.concat([base_df.reset_index(drop=True), mm_full.reset_index(drop=True)], axis=1)

    cat_cols = [c for c in X_full.columns if X_full[c].dtype == "object" or str(X_full[c].dtype) in ("str", "string")]
    num_cols = [c for c in X_full.columns if c not in cat_cols]

    _, _, pre1, clf1, reg1 = fit_predict_model1_spline_glm(
        X_full, X_full.iloc[:2], y_bin, y_reg, cat_cols, num_cols, SPLINE_CANDIDATE_COLS
    )
    _, _, _, _, _, m2_art = fit_predict_model2_lgbm(
        X_full, X_full.iloc[:2], y_bin, y_reg, cat_cols, authors, return_shap=False
    )
    _, _, _, m3_art = fit_predict_model3_multimodal_neural(
        X_full, X_full.iloc[:2], text_streams, {k: v[:2] for k, v in text_streams.items()},
        y_bin, y_reg, cat_cols, num_cols, authors,
    )

    eps = 1e-5
    meta_mat = np.column_stack([
        logit(np.clip(oof_df["m1_prob"].values, eps, 1 - eps)),
        logit(np.clip(oof_df["m2_prob"].values, eps, 1 - eps)),
        logit(np.clip(oof_df["m3_prob"].values, eps, 1 - eps)),
        oof_df["m1_reg"].values,
        oof_df["m2_reg"].values,
        oof_df["m3_reg"].values,
    ])
    m_sc = StandardScaler().fit(meta_mat)
    M_z = m_sc.transform(meta_mat)
    m_clf = LogisticRegression(C=0.10, max_iter=500).fit(M_z, y_bin)
    m_reg = Ridge(alpha=200.0).fit(M_z, y_reg)

    medians = {c: float(X_full[c].median()) for c in num_cols}
    return ViralityChampionBundle(
        mm_extractor=mm,
        cat_cols=cat_cols,
        num_cols=num_cols,
        m1_bundle={"pre": pre1, "clf": clf1, "reg": reg1},
        m2_bundle=m2_art,
        m3_bundle=m3_art,
        meta_bundle={"scaler": m_sc, "clf": m_clf, "reg": m_reg},
        global_threshold=global_thresh,
        tier_thresholds=tier_thresholds,
        feature_medians=medians,
        version="v1.0.0",
    )
