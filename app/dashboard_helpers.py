"""Shared business translation, report loaders, Fairlearn audit, and live inference helpers
for the Module 5 Stakeholder & Ethical Compliance Dashboard.
"""
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_ratio,
    equalized_odds_difference,
    false_negative_rate,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import f1_score, precision_score

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(APP_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from explanation_store import ExplanationStore  # noqa: E402
from schemas import ViralityPredictionRequest  # noqa: E402

FEATURE_PLAIN_LABELS: Dict[str, str] = {
    "seq_post_idx": "Account Posting Sequence Depth (Channel Maturity)",
    "log_seq_post_idx": "Account Posting History Curve",
    "fmt_x_goal_x_overlay": "Format + Content Goal + Text Overlay Match",
    "fmt_x_cat": "Format Paired with Visual Subject Type",
    "goal_x_overlay": "Content Goal Paired with Text Overlay",
    "fmt_x_goal": "Format Paired with Content Goal",
    "fmt_x_overlay": "Format Paired with Text Overlay",
    "prof_x_overlay": "Studio Polish Paired with Text Overlay",
    "format_run_length": "Consecutive Same-Format Streak Length",
    "log_format_run_length": "Format Repetition Fatigue Curve",
    "format_switched": "Format Varied vs. Previous Post",
    "image_subcategory": "Detailed Visual Scene / Layout Tag",
    "image_category": "Primary Visual Subject Category",
    "media_type_label": "Post Format (Carousel / Reel / Photo)",
    "sentimental_goal": "Primary Audience Intent / Goal",
    "has_text_overlay_int": "On-Screen Text Hook Present",
    "is_professional_int": "Studio / Editorial Polish",
    "quality_score": "Rated Image / Frame Quality (1-10)",
    "log_post_age_days": "Post Exposure Window (Days Live)",
    "post_age_days": "Post Observation Window (Days)",
    "log_prior_posts_90d": "90-Day Posting Volume",
    "prior_posts_30d": "30-Day Posting Volume",
    "log_prior_posts_30d": "30-Day Posting Activity Curve",
    "prior_posts_7d": "7-Day Posting Burst Count",
    "log_days_since_prev": "Spacing Since Previous Post (Days)",
    "prior_same_format_share": "Historical Share of Same Format Used",
    "month_cos": "Seasonal Calendar Timing (Month)",
    "month_sin": "Seasonal Calendar Timing (Cycle)",
    "hour_cos": "Posting Time-of-Day Window (UTC)",
    "hour_sin": "Posting Time-of-Day Cycle (UTC)",
    "language_grp": "Caption Language Audience Group",
    "emoji_density": "Emoji Density in Caption",
    "prior_caption_svd_novelty": "Caption Topic Freshness vs. Past Posts",
    "prior_image_svd_novelty": "Visual Topic Freshness vs. Past Posts",
    "caption_image_cosine": "Caption-to-Visual Alignment Score",
    "cap_cta_comment": "Explicit Comment Invitation Question",
    "cap_cta_save_share": "Save / Share Prompt in Caption",
    "cap_guide_listicle": "How-To / Listicle / Guide Framing",
    "utility_or_promo_goal": "Informational or Promotional Goal",
    "caption_comment_cta_hook": "Comment Question Prompt in Caption",
    "format_is_carousel": "Multi-Slide Carousel Format",
    "is_professional_polish": "Studio / Editorial Polish Flag",
    "has_text_overlay": "On-Screen Text Overlay",
}

NEUTRAL_COUNTERFACTUAL_LABELS: Dict[str, str] = {
    "Enable On-Screen Text Hook": "What-If Scenario: Add an On-Screen Text Hook",
    "Remove Conflicting Text Overlay on Aesthetic Creative": "What-If Scenario: Remove On-Screen Text on Aesthetic Scene",
    "Add Explicit Comment Invitation Question": "What-If Scenario: Add a Comment Question to Caption",
    "Reframe Goal to Informational_Guide": "What-If Scenario: Shift Framing Toward Informational Guide",
    "Reframe Goal to Conversational_Hook": "What-If Scenario: Shift Framing Toward Conversational Hook",
    "Reframe Goal to Promotional_Conversion": "What-If Scenario: Shift Framing Toward Promotional Offer",
    "Repackage as Multi-Slide Carousel": "What-If Scenario: Repackage Draft as Multi-Slide Carousel",
    "Joint Playbook: Carousel + Info Guide + Text Hook + Comment CTA": (
        "Combined Scenario: Carousel + Info Guide + Text Hook + Comment Question"
    ),
    "Joint Aesthetic Rescue: Remove Overlay + Conversational Hook + Comment CTA": (
        "Combined Scenario: Clean Visual (No Text) + Conversational Hook + Comment Question"
    ),
}

PRESET_CASES: Dict[str, Dict[str, Any]] = {
    "Case A — Travel Guide Carousel (Nano Account, Actual Hit)": {
        "short_name": "Case A — Nano Info Carousel (Actual Hit)",
        "story": (
            "Real cohort post: A small (<10K followers) creator shares a multi-slide visa-free travel guide "
            "with festive lantern visuals and headline text. Strong alignment between Carousel format, "
            "Informational Guide framing, and text hook (+2.09 actual lift; Top-20% hit)."
        ),
        "actual_outcome": "Outperformed Creator Baseline (+2.09 lift · Top-20% Hit)",
        "payload": {
            "media_type_label": "Carousel",
            "caption": (
                "Nel 2026 viaggiare in Cina è ancora più facile Per i turisti italiani è possibile entrare "
                "senza visto, per soggiorni fino a 30 giorni. È il momento giusto per partire. La Cina ti aspetta"
            ),
            "hashtags": ["cina", "travel", "turismocinese", "visitchina", "viaggi"],
            "image_description": (
                "A promotional image featuring red Chinese lanterns with overlaid Italian text encouraging "
                "travel to China in 2026."
            ),
            "has_text_overlay": True,
            "is_professional": True,
            "quality_score": 8.0,
            "mood": "festive",
            "mood_cluster": "Informational / Functional",
            "sentimental_goal": "Informational_Guide",
            "image_category": "poster",
            "language": "it",
            "creator_tier": "Nano (<10K)",
            "posted_month": 1,
            "posted_dayofweek": 2,
            "posted_hour_utc": 17,
            "post_age_days": 13.58,
            "days_since_prev_post": 5.0,
            "prior_posts_7d": 1,
            "prior_posts_30d": 4,
            "format_run_length": 1,
            "format_switched": True,
        },
    },
    "Case B — Dramatic Coastal Reel (Unlinked Account, Honest Miss / False Positive)": {
        "short_name": "Case B — Dramatic Reel (False Positive Miss)",
        "story": (
            "Real cohort post: Elevated predicted score (26.7%) driven by non-English narrative signals and "
            "text hook, yet actual engagement fell slightly below baseline (-0.24 lift). Shows why static "
            "draft inputs cannot observe Reel pacing, trending audio, or 3-second watch retention."
        ),
        "actual_outcome": "Below Creator Baseline (-0.24 lift · Honest False Positive)",
        "payload": {
            "media_type_label": "Video/Reel",
            "caption": (
                "Cities in China revisited for 2026: coastal landmarks across Weihai, Hangzhou, "
                "Beijing, and Shanghai."
            ),
            "hashtags": ["weihai", "hangzhou", "beijing", "shanghai"],
            "image_description": (
                "An image of a rusted ship stranded in a snowy coastal area with seagulls, overlaid "
                "with text about a shipwreck in 2026."
            ),
            "has_text_overlay": True,
            "is_professional": True,
            "quality_score": 7.0,
            "mood": "dramatic",
            "mood_cluster": "Informational / Functional",
            "sentimental_goal": "Informational_Guide",
            "image_category": "poster",
            "language": "th",
            "creator_tier": "Unlinked_Followers",
            "posted_month": 12,
            "posted_dayofweek": 2,
            "posted_hour_utc": 12,
            "post_age_days": 48.09,
            "days_since_prev_post": 5.0,
            "prior_posts_7d": 1,
            "prior_posts_30d": 4,
            "format_run_length": 1,
            "format_switched": True,
        },
    },
    "Case C — Scenic Canal Reel with Text Clutter (Micro Account, Underperformed)": {
        "short_name": "Case C — Aesthetic Canal Reel (Clutter Trap)",
        "story": (
            "Real cohort post: Serene canal Reel by a Micro (10K-100K) creator featuring autumn leaves "
            "paired with an aspirational mood and on-screen text overlay. Putting text over aspirational "
            "scenery creates a strong clutter penalty (-0.346 SHAP log-odds) and matches below-baseline reach (-0.59 lift)."
        ),
        "actual_outcome": "Underperformed Creator Baseline (-0.59 lift · Text Clutter Penalty)",
        "payload": {
            "media_type_label": "Video/Reel",
            "caption": (
                "core memory unlocked fun fact suzhou has had canals for centuries, and before cars, "
                "people literally used boats like roads. life happened on the water, visiting family, going "
                "to work, bringing things home. the boats move slowly on purpose because they pass right by "
                "people's homes, so everything feels quiet and gentle"
            ),
            "hashtags": ["chinatravel", "chinalife", "chinaculture", "travelsuzhou"],
            "image_description": (
                "A serene autumn scene in Suzhou with golden ginkgo leaves framing a traditional boat ride "
                "on a calm canal."
            ),
            "has_text_overlay": True,
            "is_professional": True,
            "quality_score": 8.0,
            "mood": "serene",
            "mood_cluster": "Informational / Functional",
            "sentimental_goal": "Aesthetic_Aspirational",
            "image_category": "landscape",
            "language": "en",
            "creator_tier": "Micro (10K-100K)",
            "posted_month": 12,
            "posted_dayofweek": 0,
            "posted_hour_utc": 20,
            "post_age_days": 43.44,
            "days_since_prev_post": 5.0,
            "prior_posts_7d": 1,
            "prior_posts_30d": 4,
            "format_run_length": 1,
            "format_switched": True,
        },
    },
}


def humanize_feature_name(raw_name: str) -> str:
    """Translate internal model feature identifiers into stakeholder-friendly labels."""
    if raw_name in FEATURE_PLAIN_LABELS:
        return FEATURE_PLAIN_LABELS[raw_name]
    if raw_name.startswith("svd_tag_") or raw_name.startswith("te_reg_language") or raw_name.startswith("te_bin_"):
        return f"Audience Language / Hashtag Cluster ({raw_name})"
    if raw_name.startswith("svd_cap_"):
        return f"Caption Topic Theme Signal ({raw_name})"
    if raw_name.startswith("svd_img_"):
        return f"Visual Scene Topic Signal ({raw_name})"
    if raw_name.startswith("te_"):
        return f"Historical Category Rate ({raw_name.replace('te_bin_', '').replace('te_reg_', '')})"
    return raw_name.replace("_", " ").title()


def neutralize_counterfactual_label(raw_action: str) -> str:
    """Convert internal action label into neutral What-If framing without recommending."""
    return NEUTRAL_COUNTERFACTUAL_LABELS.get(raw_action, f"What-If Scenario: {raw_action}")


def load_reports() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Load precomputed Module 3 & Module 4 JSON audit reports from repository reports/."""
    rdir = REPO_ROOT / "reports"
    bench = json.loads((rdir / "benchmark_results_m4.json").read_text(encoding="utf-8"))
    fair = json.loads((rdir / "fairness_metrics_report.json").read_text(encoding="utf-8"))
    xai = json.loads((rdir / "xai_and_sensitivity_report.json").read_text(encoding="utf-8"))
    bias_p = rdir / "bias_detection_report.json"
    bias = json.loads(bias_p.read_text(encoding="utf-8")) if bias_p.exists() else {}
    return bench, fair, xai, bias


def load_monitoring_and_store(limit: int = 25) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Load drift monitoring, automated retraining status, and audit Explanation Store records."""
    rdir = REPO_ROOT / "reports"
    mon_p = rdir / "monitoring_report.json"
    ret_p = rdir / "retraining_status.json"
    monitoring = json.loads(mon_p.read_text(encoding="utf-8")) if mon_p.exists() else {}
    retraining = json.loads(ret_p.read_text(encoding="utf-8")) if ret_p.exists() else {}
    store = ExplanationStore()
    return monitoring, retraining, store.summarize(), store.read_recent(limit=limit)


def load_champion_bundle():
    """Load the serialized Module 4 champion meta-ensemble artifact."""
    return joblib.load(REPO_ROOT / "models" / "virality_champion_v1.joblib")


def score_validated_payload(
    bundle: Any,
    payload_dict: Dict[str, Any],
    top_k: int = 8,
    record_explanation: bool = False,
    source: str = "streamlit_scorer",
) -> Dict[str, Any]:
    """Validate incoming draft inputs via Pydantic extra='forbid' firewall and score via Champion bundle."""
    import time

    t0 = time.perf_counter()
    req = ViralityPredictionRequest(**payload_dict)
    raw_res = bundle.explain_and_recommend_single(req.model_dump(), top_k=top_k)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    enriched = copy.deepcopy(raw_res)
    enriched["validated_request"] = req.model_dump()
    for drv in enriched["top_local_treeshap_drivers"]:
        drv["plain_label"] = humanize_feature_name(drv["feature"])
    for cf in enriched["counterfactual_recommendations"]:
        cf["neutral_scenario"] = neutralize_counterfactual_label(cf["action"])
    if record_explanation:
        entry = ExplanationStore().log_prediction(
            payload=enriched["validated_request"],
            prediction=enriched,
            source=source,
            latency_ms=latency_ms,
        )
        enriched["explanation_id"] = entry["explanation_id"]
    return enriched


def compute_fairlearn_tier_audit(fairness_report: Dict[str, Any], mode: str = "mitigated") -> Dict[str, Any]:
    """Reconstruct exact subgroup contingency arrays from locked OOF rates and compute
    genuine Fairlearn MetricFrame + Parity metrics across the 4 matched follower tiers.
    """
    if mode == "global":
        groups_meta = fairness_report["pre_mitigation"]["creator_tier"]["groups"]
        policy_label = "Global Unmitigated Threshold (0.205)"
    elif mode == "reweighted":
        groups_meta = fairness_report["in_processing_reweighted_lgbm"]["groups"]
        policy_label = "In-Processing Inverse Tier Reweighting (0.195)"
    else:
        base_rates = {
            g["group"]: (g["actual_viral_rate"], g["accounts"])
            for g in fairness_report["pre_mitigation"]["creator_tier"]["groups"]
        }
        groups_meta = []
        for g in fairness_report["post_mitigation_threshold_optimizer"]["groups"]:
            item = dict(g)
            vr, accts = base_rates[g["group"]]
            item["actual_viral_rate"] = vr
            item["accounts"] = accts
            item["threshold_used"] = g["median_cv_threshold"]
            groups_meta.append(item)
        policy_label = "Equalized-Odds Tier Calibrated Thresholds (v1.0.0 Production)"

    matched_rows = [g for g in groups_meta if g["group"] != "Unlinked_Followers"]
    y_true_all, y_pred_all, sf_all = [], [], []
    summary_rows: List[Dict[str, Any]] = []

    for g in groups_meta:
        n = int(g["n"])
        n_pos = int(round(n * float(g["actual_viral_rate"])))
        n_neg = n - n_pos
        tp = int(round(n_pos * float(g["tpr"])))
        fn = n_pos - tp
        fp = int(round(n_neg * float(g["fpr"])))
        tn = n_neg - fp

        summary_rows.append({
            "Creator Tier": g["group"],
            "Posts (n)": n,
            "Threshold": float(g["threshold_used"]),
            "Selection Rate (%)": round(float(g["selection_rate"]) * 100, 2),
            "Breakout Detection / Recall (%)": round(float(g["tpr"]) * 100, 2),
            "Missed Hit Rate / FNR (%)": round(float(g["fnr"]) * 100, 2),
            "False Alarm Rate / FPR (%)": round(float(g["fpr"]) * 100, 2),
            "Precision (%)": round(float(g["precision"]) * 100, 2),
            "F1 Score": round(float(g["f1"]), 4),
        })

        if g["group"] != "Unlinked_Followers":
            yt = np.array([1] * n_pos + [0] * n_neg, dtype=int)
            yp = np.array([1] * tp + [0] * fn + [1] * fp + [0] * tn, dtype=int)
            sf = np.array([g["group"]] * n, dtype=object)
            y_true_all.append(yt)
            y_pred_all.append(yp)
            sf_all.append(sf)

    y_t = np.concatenate(y_true_all)
    y_p = np.concatenate(y_pred_all)
    s_f = np.concatenate(sf_all)

    mf = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "tpr_recall": true_positive_rate,
            "fnr_missed": false_negative_rate,
            "fpr_false_alarm": false_positive_rate,
            "precision": lambda yt, yp: precision_score(yt, yp, zero_division=0),
            "f1": lambda yt, yp: f1_score(yt, yp, zero_division=0),
        },
        y_true=y_t,
        y_pred=y_p,
        sensitive_features=s_f,
    )

    dp_ratio = float(demographic_parity_ratio(y_t, y_p, sensitive_features=s_f))
    eq_odds_diff = float(equalized_odds_difference(y_t, y_p, sensitive_features=s_f))
    tprs = mf.by_group["tpr_recall"]
    fnrs = mf.by_group["fnr_missed"]
    tpr_di_ratio = float(tprs.min() / max(tprs.max(), 1e-9))
    fnr_gap_pp = float((fnrs.max() - fnrs.min()) * 100.0)

    return {
        "policy_label": policy_label,
        "metric_frame_by_group": mf.by_group.reset_index(),
        "table_df": pd.DataFrame(summary_rows),
        "fairlearn_dp_ratio": round(dp_ratio, 4),
        "fairlearn_tpr_di_ratio": round(tpr_di_ratio, 4),
        "fairlearn_eq_odds_diff": round(eq_odds_diff, 4),
        "fairlearn_fnr_gap_pp": round(fnr_gap_pp, 2),
        "passes_four_fifths_tpr": tpr_di_ratio >= 0.80,
    }
