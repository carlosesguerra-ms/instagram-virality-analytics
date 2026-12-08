"""Module 4 (Sprint 2): Global TreeSHAP, Local SHAP vs LIME, Counterfactuals & Sensitivity Audit."""
import ast
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from features_modeling import build_single_request_features
from models_bundle import ViralityChampionBundle, fit_production_bundle


def map_feature_family(fn: str) -> str:
    if any(k in fn for k in ["post_age", "posted_year", "month_", "hour_", "dow_", "is_weekend"]):
        return "1_Temporal_Snapshot_Controls"
    if any(k in fn for k in ["seq_", "first_observed", "days_since", "gap_", "prior_posts", "cadence_", "format_run", "switched", "prior_same", "prior_goal", "prior_cat", "delta_"]):
        return "2_Within_Creator_Cadence_Novelty"
    if any(k in fn for k in ["svd_", "caption_image_cosine", "prior_caption_svd", "prior_image_svd"]):
        return "3_Multimodal_Text_VLM_Semantics"
    if any(k in fn for k in ["sentimental_goal", "mood", "fmt_x_goal", "goal_x_overlay"]):
        return "4_Communicative_Intent_&_Mood"
    if any(k in fn for k in ["text_overlay", "professional", "quality", "editing_level", "image_cat", "image_sub", "fmt_x_cat", "fmt_x_overlay", "prof_x_overlay", "img_has_", "media_type"]):
        return "5_Visual_Editing_&_Subject"
    return "6_Caption_Structure_Hooks_&_Lang"


def compute_global_shap_summary(
    lgb_fnames: List[str],
    shap_clf: np.ndarray,
    shap_reg: np.ndarray,
    meta: pd.DataFrame,
) -> Dict[str, Any]:
    df = pd.DataFrame({
        "feature": lgb_fnames,
        "mean_abs_shap_clf": np.mean(np.abs(shap_clf), axis=0),
        "mean_abs_shap_reg": np.mean(np.abs(shap_reg), axis=0),
        "std_shap_clf": np.std(shap_clf, axis=0),
    }).sort_values("mean_abs_shap_clf", ascending=False)
    df["family"] = df["feature"].apply(map_feature_family)

    fam_tbl = df.groupby("family").agg(
        n_features=("feature", "size"),
        sum_abs_shap_clf=("mean_abs_shap_clf", "sum"),
        sum_abs_shap_reg=("mean_abs_shap_reg", "sum"),
    )
    fam_tbl["share_clf_pct"] = 100.0 * fam_tbl["sum_abs_shap_clf"] / fam_tbl["sum_abs_shap_clf"].sum()
    fam_tbl["share_reg_pct"] = 100.0 * fam_tbl["sum_abs_shap_reg"] / fam_tbl["sum_abs_shap_reg"].sum()
    fam_tbl = fam_tbl.sort_values("share_clf_pct", ascending=False).reset_index()

    ov_idx = lgb_fnames.index("has_text_overlay_int")
    fgo_idx = [i for i, n in enumerate(lgb_fnames) if "fmt_x_goal_x_overlay" in n or "goal_x_overlay" in n or "fmt_x_overlay" in n]
    combined_ov_shap = shap_clf[:, ov_idx] + np.sum(shap_clf[:, fgo_idx], axis=1)

    overlay_interactions = []
    for fmt, goal in [
        ("Carousel", "Promotional_Conversion"),
        ("Carousel", "Informational_Guide"),
        ("Video/Reel", "Promotional_Conversion"),
        ("Video/Reel", "Conversational_Hook"),
        ("Photo", "Informational_Guide"),
        ("Video/Reel", "Aesthetic_Aspirational"),
    ]:
        sub = combined_ov_shap[(meta["media_type_label"].values == fmt) & (meta["sentimental_goal"].values == goal)]
        ov_vals = meta.loc[(meta["media_type_label"] == fmt) & (meta["sentimental_goal"] == goal), "has_text_overlay_int"].values
        s1 = float(np.mean(sub[ov_vals == 1])) if np.any(ov_vals == 1) else 0.0
        s0 = float(np.mean(sub[ov_vals == 0])) if np.any(ov_vals == 0) else 0.0
        overlay_interactions.append({
            "format": fmt,
            "sentimental_goal": goal,
            "overlay_1_shap": round(s1, 4),
            "overlay_0_shap": round(s0, 4),
            "delta_shap": round(s1 - s0, 4),
        })

    return {
        "top22_features": df.head(22).to_dict(orient="records"),
        "family_shares": fam_tbl.to_dict(orient="records"),
        "overlay_3way_interactions": overlay_interactions,
    }


def compute_local_lime_surrogate(
    bundle: ViralityChampionBundle,
    payload: Dict[str, Any],
    n_samples: int = 800,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute an authentic kernel-weighted Ridge LIME surrogate around 1 post instance."""
    rng = np.random.default_rng(seed)
    pert_features = [
        ("has_text_overlay", "binary"),
        ("is_professional", "binary"),
        ("quality_score", "cont", 4.0, 9.8, 1.0),
        ("sentimental_goal", "cat", ["Informational_Guide", "Promotional_Conversion", "Conversational_Hook", "Aesthetic_Aspirational", "High_Arousal_Excitement"]),
        ("media_type_label", "cat", ["Video/Reel", "Carousel", "Photo"]),
        ("has_comment_cta", "binary"),
        ("format_switched", "binary"),
        ("prior_posts_30d", "cont", 0.0, 20.0, 2.5),
    ]

    base_cap = str(payload.get("caption", "")).strip()
    has_q = "?" in base_cap or "comment" in base_cap.lower()

    def build_row_vec(p: Dict[str, Any]) -> np.ndarray:
        return np.array([
            float(bool(p.get("has_text_overlay", False))),
            float(bool(p.get("is_professional", False))),
            float(p.get("quality_score", 7.0)),
            1.0 if p.get("sentimental_goal") in ("Informational_Guide", "Promotional_Conversion", "Conversational_Hook") else 0.0,
            1.0 if p.get("media_type_label") == "Carousel" else 0.0,
            1.0 if ("comment" in str(p.get("caption", "")).lower() or "?" in str(p.get("caption", ""))) else 0.0,
            float(bool(p.get("format_switched", True))),
            float(p.get("prior_posts_30d", 4.0)),
        ], dtype=float)

    base_vec = build_row_vec(payload)
    batch_df_rows = []
    batch_caps, batch_imgs, batch_tags = [], [], []
    Z_rows = []

    for i in range(n_samples):
        cand = copy.deepcopy(payload)
        if i > 0:
            cand["has_text_overlay"] = bool(rng.integers(0, 2))
            cand["is_professional"] = bool(rng.integers(0, 2))
            cand["quality_score"] = float(np.clip(rng.normal(payload.get("quality_score", 7.0), 1.1), 4.0, 9.8))
            cand["sentimental_goal"] = str(rng.choice(["Informational_Guide", "Promotional_Conversion", "Conversational_Hook", "Aesthetic_Aspirational", "High_Arousal_Excitement"]))
            cand["media_type_label"] = str(rng.choice(["Video/Reel", "Carousel", "Photo"]))
            add_cta = bool(rng.integers(0, 2))
            cand["caption"] = (base_cap + " Which one do you prefer? Comment below!") if add_cta else base_cap.replace("?", "").replace("comment", "save")
            cand["format_switched"] = bool(rng.integers(0, 2))
            cand["prior_posts_30d"] = float(np.clip(rng.normal(payload.get("prior_posts_30d", 4.0), 2.5), 0.0, 20.0))
        df1, ts1 = build_single_request_features(cand)
        batch_df_rows.append(df1)
        batch_caps.append(ts1["caption"][0])
        batch_imgs.append(ts1["image_desc"][0])
        batch_tags.append(ts1["hashtags"][0])
        Z_rows.append(build_row_vec(cand))

    B_df = pd.concat(batch_df_rows, ignore_index=True)
    B_ts = {"caption": np.array(batch_caps), "image_desc": np.array(batch_imgs), "hashtags": np.array(batch_tags)}
    probs = bundle.predict_batch(B_df, B_ts, compute_shap=False)["ens_prob"]

    Z = np.vstack(Z_rows)
    sc = StandardScaler().fit(Z)
    Zs = sc.transform(Z)
    dists = np.linalg.norm(Zs - Zs[0], axis=1)
    sigma = float(np.sqrt(Zs.shape[1]) * 0.75)
    weights = np.exp(-(dists ** 2) / (sigma ** 2))

    lime_reg = Ridge(alpha=1.5).fit(Zs, probs, sample_weight=weights)
    r2_fid = float(lime_reg.score(Zs, probs, sample_weight=weights))
    feat_names = [
        "has_text_overlay", "is_professional_polish", "quality_score",
        "utility_or_promo_goal", "format_is_carousel", "caption_comment_cta_hook",
        "format_switched", "prior_posts_30d",
    ]
    coefs = sorted(
        [{"feature": fn, "lime_weight": round(float(w), 5), "instance_value": round(float(v), 3)}
         for fn, w, v in zip(feat_names, lime_reg.coef_, base_vec)],
        key=lambda d: abs(d["lime_weight"]),
        reverse=True,
    )
    return {"base_prob": round(float(probs[0]), 4), "local_r2_fidelity": round(r2_fid, 4), "n_perturbations": n_samples, "lime_weights": coefs}


def run_sensitivity_stress_test(
    bundle: ViralityChampionBundle,
    base_df: pd.DataFrame,
    text_streams: Dict[str, np.ndarray],
    meta: pd.DataFrame,
    fold0_split: Tuple[np.ndarray, np.ndarray],
    oof_df: pd.DataFrame,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Evaluate strict Out-of-Fold (Fold 0 unseen creators) degradation under numeric & VLM label noise."""
    tr_idx, val_idx = fold0_split
    fold0_bundle = fit_production_bundle(
        base_df.iloc[tr_idx].reset_index(drop=True),
        {k: v[tr_idx] for k, v in text_streams.items()},
        meta.iloc[tr_idx].reset_index(drop=True),
        oof_df.iloc[tr_idx].reset_index(drop=True),
        bundle.global_threshold,
        bundle.tier_thresholds,
    )

    rng = np.random.default_rng(seed)
    X_val = base_df.iloc[val_idx].reset_index(drop=True)
    ts_val = {k: v[val_idx] for k, v in text_streams.items()}
    y_val = meta["is_viral_format_top20"].values[val_idx].astype(int)
    authors_v = meta["author_id_hash"].values[val_idx]
    posted_v = meta["posted_at"].values[val_idx]
    codes_v = meta["code"].values[val_idx]

    p_clean = fold0_bundle.predict_batch(X_val, ts_val, authors=authors_v, posted_at=posted_v, codes=codes_v)["ens_prob"]
    auc_clean = float(roc_auc_score(y_val, p_clean))
    pr_clean = float(average_precision_score(y_val, p_clean))

    scenarios = [
        ("0_Baseline_Unperturbed_OOF_Fold0", 0.0, 0.0),
        ("1_Mild_VLM_Noise (sigma=0.10, 5% flip)", 0.10, 0.05),
        ("2_Moderate_Noise (sigma=0.25, 15% flip)", 0.25, 0.15),
        ("3_Severe_Corruption (sigma=0.50, 30% flip)", 0.50, 0.30),
    ]
    num_noise_cols = ["quality_score", "log_word_count", "log_hashtag_count", "emoji_density", "log_days_since_prev", "log_prior_posts_30d"]
    cat_noise_cols = ["mood", "sentimental_goal", "image_category"]

    results = []
    for label, sigma, flip_rate in scenarios:
        if sigma == 0.0 and flip_rate == 0.0:
            results.append({"scenario": label, "roc_auc": round(auc_clean, 4), "delta_auc": 0.0, "pr_auc": round(pr_clean, 4), "rank_corr_vs_clean": 1.0})
            continue
        Xp = X_val.copy()
        for c in num_noise_cols:
            if c in Xp.columns:
                std_c = max(float(Xp[c].std()), 1e-3)
                Xp[c] = Xp[c] + rng.normal(0.0, sigma * std_c, size=len(Xp))
        for c in cat_noise_cols:
            if c in Xp.columns:
                mask = rng.random(len(Xp)) < flip_rate
                pool = Xp[c].unique()
                Xp.loc[mask, c] = rng.choice(pool, size=int(mask.sum()))
        tov_str = Xp["has_text_overlay_int"].astype(int).astype(str)
        Xp["fmt_x_goal"] = Xp["media_type_label"].astype(str) + "__" + Xp["sentimental_goal"].astype(str)
        Xp["fmt_x_goal_x_overlay"] = Xp["fmt_x_goal"] + "__ov" + tov_str
        Xp["fmt_x_cat"] = Xp["media_type_label"].astype(str) + "__" + Xp["image_category"].astype(str)

        pp = fold0_bundle.predict_batch(Xp, ts_val, authors=authors_v, posted_at=posted_v, codes=codes_v)["ens_prob"]
        auc_p = float(roc_auc_score(y_val, pp))
        pr_p = float(average_precision_score(y_val, pp))
        rank_r = float(np.corrcoef(p_clean, pp)[0, 1])
        results.append({
            "scenario": label,
            "roc_auc": round(auc_p, 4),
            "delta_auc": round(auc_p - auc_clean, 4),
            "pr_auc": round(pr_p, 4),
            "rank_corr_vs_clean": round(rank_r, 4),
        })
    return results


def _parse_hashtag_list(val: Any) -> List[str]:
    if isinstance(val, list):
        return [str(t).strip().lstrip("#") for t in val[:12]]
    s = str(val or "").strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [str(t).strip().lstrip("#") for t in parsed[:12]]
        except Exception:
            pass
    return [t.strip().lstrip("#") for t in s.split()[:12] if t.strip()]


def build_diagnostic_case_payloads(meta: pd.DataFrame, oof_df: pd.DataFrame) -> List[Tuple[str, Dict[str, Any]]]:
    """Select 3 real anonymized cohort cases (True Positive Hit, False Positive Video, Borderline Negative) for SHAP+LIME+Counterfactuals."""
    merged = meta.copy()
    merged["ens_prob"] = oof_df["ens_prob"].values
    merged["ens_reg"] = oof_df["ens_reg"].values

    tp_car = merged[(merged["media_type_label"] == "Carousel") & (merged["is_viral_format_top20"] == 1) & (merged["creator_tier"] == "Nano (<10K)")].sort_values("ens_prob", ascending=False).iloc[0]
    fp_vid = merged[(merged["media_type_label"] == "Video/Reel") & (merged["sentimental_goal"] == "Informational_Guide") & (merged["virality_tier"] == "1_Below_Median")].sort_values("ens_prob", ascending=False).iloc[0]
    aes_sub = merged[(merged["media_type_label"] == "Video/Reel") & (merged["sentimental_goal"] == "Aesthetic_Aspirational") & (merged["has_text_overlay_int"] == 1) & (merged["is_viral_format_top20"] == 0) & (merged["ens_prob"] <= 0.195)]
    tn_aes = aes_sub.sort_values("ens_prob", ascending=False).iloc[0]

    cases = []
    for label, row in [
        ("Case A — True Positive (Nano Carousel Hit)", tp_car),
        ("Case B — False Positive (Video/Reel Info Miss)", fp_vid),
        ("Case C — Borderline Negative (Aesthetic Reel Clutter)", tn_aes),
    ]:
        dt = pd.to_datetime(row["posted_at"], utc=True)
        cases.append((label, {
            "code": str(row["code"]),
            "media_type_label": str(row["media_type_label"]),
            "caption": str(row["caption_clean_filled"] or "")[:500],
            "hashtags": _parse_hashtag_list(row["hashtags"]),
            "image_description": str(row["image_description"] or "")[:500],
            "has_text_overlay": bool(row["has_text_overlay_int"]),
            "is_professional": bool(row["is_professional_int"]),
            "quality_score": float(row["quality_score"]),
            "mood": str(row["mood"]),
            "sentimental_goal": str(row["sentimental_goal"]),
            "image_category": str(row["image_category"]),
            "language": str(row["language"] or "en"),
            "creator_tier": str(row["creator_tier"]),
            "post_age_days": float(row["post_age_days"]),
            "posted_year": int(row["posted_year"]),
            "posted_month": int(dt.month),
            "posted_dayofweek": int(dt.dayofweek),
            "posted_hour_utc": int(dt.hour),
            "actual_is_viral_top20": int(row["is_viral_format_top20"]),
            "actual_engagement_lift": round(float(row["engagement_lift_composite"]), 4),
            "oof_ens_prob": round(float(row["ens_prob"]), 4),
        }))
    return cases
