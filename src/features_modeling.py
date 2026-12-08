"""Module 4 (Sprint 2): Zero-Leakage Modeling Feature Engineering & Serve Parity.

Guarantees identical pre-publish feature transformations across:
  1. 5-Fold GroupKFold Training & Validation (`capstone_instagram_final.parquet`)
  2. Single-request FastAPI `/predict` inference & Counterfactual Search

Strictly enforces the Module 1-3 anti-leakage firewall plus quarantine of the
covertly outcome-gated `fashion_*` annotations (>3,019 likes selection bias).
"""
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

from data_pipeline import resolve_data_dir

BLACKLIST_COLS = frozenset({
    "code", "post_url", "author_id_hash", "scraped_at", "is_active_variance_acct",
    "likes", "comments_count", "views", "er_by_followers", "like_comment_sum",
    "loo_baseline_likes", "loo_baseline_comments_count",
    "lift_ratio_likes", "lift_log_likes", "lift_log_comments_count", "lift_log_views",
    "engagement_lift_composite", "loo_std_lift", "engagement_z_score_loo",
    "format_rank_pct", "is_viral_format_top20", "is_viral_global_top20", "virality_tier",
    "username", "full_name", "bio", "profile_pic_url",
    "location_name", "location_lat", "location_lng",
})

COVERT_LEAKAGE_COLS = frozenset({
    "fashion_visual_style", "fashion_copy_strategy", "fashion_cta_type",
})

TEMPORAL_AND_AGE_COLS: List[str] = [
    "log_post_age_days", "post_age_days", "posted_year",
    "month_sin", "month_cos", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend",
]

CADENCE_COLS: List[str] = [
    "seq_post_idx", "log_seq_post_idx", "is_first_observed_post",
    "log_days_since_prev", "gap_vs_prior_mean_ratio",
    "prior_posts_7d", "log_prior_posts_7d", "prior_posts_30d", "log_prior_posts_30d",
    "log_prior_posts_90d", "cadence_burst_ratio", "format_run_length", "log_format_run_length",
    "format_switched", "goal_switched", "cat_switched", "prior_same_format_share",
    "prior_goal_novelty", "prior_cat_novelty", "delta_text_overlay_vs_prior",
    "delta_word_count_vs_prior", "delta_quality_vs_prior", "delta_hashtag_vs_prior",
]

CAT_COLS: List[str] = [
    "media_type_label", "sentimental_goal", "mood", "mood_cluster",
    "editing_level", "image_category", "image_subcategory", "language_grp",
    "fmt_x_goal", "fmt_x_overlay", "goal_x_overlay", "fmt_x_goal_x_overlay",
    "fmt_x_cat", "prof_x_overlay",
]

SPLINE_CANDIDATE_COLS: List[str] = [
    "log_post_age_days", "log_days_since_prev", "log_format_run_length",
    "log_word_count", "caption_image_cosine", "prior_image_svd_novelty",
    "quality_score", "log_prior_posts_30d",
]

MAJOR_LANGS = {"en", "ja", "ko", "id", "ru", "es", "it", "zh-cn", "zh-tw", "fr", "pt", "de", "th", "vi"}

PROTECTED_TIER_ORDER = [
    "Nano (<10K)", "Micro (10K-100K)", "Macro (100K-1M)", "Mega (1M+)", "Unlinked_Followers"
]


def assign_creator_tier_series(followers: pd.Series) -> pd.Series:
    return pd.Series(
        np.where(
            followers.isna(),
            "Unlinked_Followers",
            np.where(
                followers < 10_000,
                "Nano (<10K)",
                np.where(
                    followers < 100_000,
                    "Micro (10K-100K)",
                    np.where(followers < 1_000_000, "Macro (100K-1M)", "Mega (1M+)"),
                ),
            ),
        ),
        index=followers.index,
    )


def _extract_core_features_from_raw(raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Transform pre-publish structural, lexical, and visual columns into model features."""
    df = pd.DataFrame(index=raw.index)
    cap = raw["caption_clean_filled"].fillna("").astype(str)
    img = raw["image_description"].fillna("").astype(str)
    tags = raw["hashtags"].fillna("").astype(str)
    cap_low = cap.str.lower()
    img_low = img.str.lower()

    df["media_type_label"] = raw["media_type_label"].astype(str)
    df["sentimental_goal"] = raw["sentimental_goal"].astype(str)
    df["mood"] = raw["mood"].astype(str)
    df["mood_cluster"] = raw["mood_cluster"].astype(str)
    df["editing_level"] = raw["editing_level"].astype(str)
    df["image_category"] = raw["image_category"].astype(str)
    df["image_subcategory"] = raw["image_subcategory"].fillna("Unknown").astype(str)

    lang_raw = raw["language"].fillna("unknown").astype(str)
    df["language_grp"] = lang_raw.where(lang_raw.isin(MAJOR_LANGS | {"unknown"}), "other")
    df["is_english"] = raw["is_english"].astype(int)

    tov_str = raw["has_text_overlay_int"].astype(int).astype(str)
    prof_str = raw["is_professional_int"].astype(int).astype(str)
    df["fmt_x_goal"] = df["media_type_label"] + "__" + df["sentimental_goal"]
    df["fmt_x_overlay"] = df["media_type_label"] + "__ov" + tov_str
    df["goal_x_overlay"] = df["sentimental_goal"] + "__ov" + tov_str
    df["fmt_x_goal_x_overlay"] = df["fmt_x_goal"] + "__ov" + tov_str
    df["fmt_x_cat"] = df["media_type_label"] + "__" + df["image_category"]
    df["prof_x_overlay"] = "p" + prof_str + "_ov" + tov_str

    df["is_professional_int"] = raw["is_professional_int"].astype(float)
    df["has_text_overlay_int"] = raw["has_text_overlay_int"].astype(float)
    df["quality_score"] = raw["quality_score"].astype(float)

    wc = raw["word_count"].clip(lower=0).astype(float)
    clen = raw["caption_char_len"].clip(lower=0).astype(float)
    hc = raw["hashtag_count"].clip(lower=0).astype(float)
    ec = raw["emoji_count"].clip(lower=0).astype(float)

    df["log_word_count"] = np.log1p(wc)
    df["log_caption_char_len"] = np.log1p(clen)
    df["chars_per_word"] = clen / (wc + 1.0)
    df["hashtag_count"] = hc
    df["log_hashtag_count"] = np.log1p(hc)
    df["hashtag_density"] = hc / (wc + 1.0)
    df["log_emoji_count"] = np.log1p(ec)
    df["emoji_density"] = ec / (clen + 1.0)
    df["has_question_mark"] = raw["has_question_mark"].astype(float)
    df["has_exclamation"] = raw["has_exclamation"].astype(float)
    df["has_mention"] = raw["has_mention"].astype(float)

    df["newline_count"] = cap.str.count("\n").astype(float)
    df["log_newline_count"] = np.log1p(df["newline_count"])
    first_lines = cap.apply(lambda s: s.split("\n")[0] if s else "")
    df["log_first_line_len"] = np.log1p(first_lines.str.len().astype(float))
    df["first_line_has_q"] = first_lines.str.contains(r"\?", regex=True).astype(float)
    df["cap_upper_ratio"] = cap.apply(lambda s: sum(1 for ch in s if ch.isupper()) / (len(s) + 1.0))
    df["cap_digit_count"] = cap.str.count(r"\d").astype(float)
    df["log_img_desc_len"] = np.log1p(img.str.len().astype(float))
    df["cap_to_img_len_ratio"] = df["log_caption_char_len"] / (df["log_img_desc_len"] + 1.0)
    df["is_empty_caption_text"] = (cap.str.strip() == "").astype(float)

    df["cap_cta_comment"] = cap_low.str.contains(
        r"\b(?:comment|comenta|drop a|tell me|let me know|which one|what do you think)\b|留言|评论|評論", regex=True
    ).astype(float)
    df["cap_cta_save_share"] = cap_low.str.contains(
        r"\b(?:save this|save for|bookmark|share this|send this|tag a|tag someone)\b|收藏|分享", regex=True
    ).astype(float)
    df["cap_cta_dm_link"] = cap_low.str.contains(
        r"\b(?:link in bio|dm me|dm us|click the link|shop now|register|sign up|book now|available now)\b|私訊|私信|連結", regex=True
    ).astype(float)
    df["cap_giveaway_promo"] = cap_low.str.contains(
        r"\b(?:giveaway|win a|free|discount|promo|code|off|sale|limited|launch|new drop)\b|抽獎|抽奖|優惠|折扣|免費", regex=True
    ).astype(float)
    df["cap_guide_listicle"] = cap_low.str.contains(
        r"\b(?:guide|tips|how to|top \d|best \d|\d+ ways|\d+ things|secret|mistake|must[- ]?(?:visit|try|see|have)|hidden gem|itinerary|review)\b|攻略|推薦|必去|必吃", regex=True
    ).astype(float)
    df["cap_has_price_currency"] = cap.str.contains(r"[\$€£¥₹]|hk\$|usd|eur|sgd|rm\d|nt\$", case=False, regex=True).astype(float)
    df["cap_has_bullet_or_numlist"] = cap.str.contains(r"(?:^|\n)\s*(?:[-•▪️✅📍👉🔥✨1-9][\.\)]|\d+\s*[-–])", regex=True).astype(float)
    df["cap_first_person_story"] = cap_low.str.contains(
        r"\b(?:i was|i never|my first|when i|i tried|i finally|storytime|honestly|pov)\b", regex=True
    ).astype(float)
    df["cap_urgent_curiosity"] = cap_low.str.contains(
        r"\b(?:wait|stop|don't|never|why|truth|actually|finally|warning|psa|unpopular)\b", regex=True
    ).astype(float)
    df["cap_has_credits_repost"] = cap_low.str.contains(r"\b(?:credits?|repost|via @|douyin|小红书|小紅書)\b", regex=True).astype(float)
    df["cap_has_fyp_viral_tag"] = (cap_low + " " + tags.str.lower()).str.contains(r"\b(?:fyp|foryou|viral|explorepage|trending)\b", regex=True).astype(float)

    df["img_has_text_or_graphic"] = img_low.str.contains(
        r"\b(?:text|caption|banner|overlay|logo|graphic|font|headline|title|words|sign|poster|flyer|infographic|collage|split[- ]?screen|screenshot)\b", regex=True
    ).astype(float)
    df["img_has_person_face"] = img_low.str.contains(
        r"\b(?:woman|man|person|people|girl|boy|couple|friends|family|group|portrait|smiling|smile|face|selfie)\b", regex=True
    ).astype(float)
    df["img_has_smiling"] = img_low.str.contains(r"\b(?:smiling|smile|laughing|joyful|happy)\b", regex=True).astype(float)
    df["img_has_crowd_action"] = img_low.str.contains(
        r"\b(?:crowd|audience|stage|event|running|jumping|dancing|walking|swimming|surfing|hiking|climbing|skiing|riding|playing)\b", regex=True
    ).astype(float)
    df["img_has_food_drink"] = img_low.str.contains(
        r"\b(?:food|dish|plate|meal|coffee|cafe|drink|cocktail|dessert|cake|ramen|sushi|burger|pizza|restaurant|table|bowl|tea)\b", regex=True
    ).astype(float)
    df["img_has_luxury_hotel_arch"] = img_low.str.contains(
        r"\b(?:hotel|resort|pool|villa|suite|luxury|interior|architecture|building|skyline|rooftop|yacht)\b", regex=True
    ).astype(float)
    df["img_has_nature_scenic"] = img_low.str.contains(
        r"\b(?:mountain|beach|ocean|sea|sunset|sunrise|forest|lake|waterfall|sky|clouds|snow|landscape|scenic)\b", regex=True
    ).astype(float)
    df["img_has_product_fashion"] = img_low.str.contains(
        r"\b(?:outfit|dress|jacket|shoes|bag|handbag|watch|jewelry|product|bottle|packaging|skincare|makeup|wearing)\b", regex=True
    ).astype(float)
    df["img_has_bold_promo"] = img_low.str.contains(
        r"\b(?:bold|promotional|promoting|advertisement|announcement|flyer|poster|bold text)\b", regex=True
    ).astype(float)

    df["log_post_age_days"] = np.log1p(raw["post_age_days"].clip(lower=0).astype(float))
    df["post_age_days"] = raw["post_age_days"].astype(float)
    df["posted_year"] = raw["posted_year"].astype(float)
    df["month_sin"] = np.sin(2 * np.pi * raw["posted_month"].astype(float) / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * raw["posted_month"].astype(float) / 12.0)
    df["hour_sin"] = np.sin(2 * np.pi * raw["posted_hour_utc"].astype(float) / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * raw["posted_hour_utc"].astype(float) / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * raw["posted_dayofweek"].astype(float) / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * raw["posted_dayofweek"].astype(float) / 7.0)
    df["is_weekend"] = raw["is_weekend"].astype(float)

    text_streams = {
        "caption": cap.values,
        "image_desc": img.values,
        "hashtags": tags.values,
    }
    return df, text_streams


def resolve_final_cohort_df() -> pd.DataFrame:
    """Load validated Module 3 cohort (CSV preferred for exact AI-indications row order parity)."""
    data_dir = resolve_data_dir()
    csv_path = data_dir / "final" / "capstone_instagram_final.csv"
    pq_path = data_dir / "final" / "capstone_instagram_final.parquet"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    if pq_path.exists():
        return pd.read_parquet(pq_path)
    raise FileNotFoundError(f"Validated dataset not found in {data_dir / 'final'}")


def load_and_build_base_features() -> Tuple[pd.DataFrame, Dict[str, np.ndarray], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load validated cohort and engineer strict zero-leakage pre-publish + backward cadence features."""
    raw = resolve_final_cohort_df()
    df, text_streams = _extract_core_features_from_raw(raw)

    meta = raw[[
        "code", "author_id_hash", "posted_at", "media_type_label",
        "is_viral_format_top20", "engagement_lift_composite",
        "virality_tier", "engagement_z_score_loo", "lift_log_views",
        "followers", "author_is_verified", "acct_total_clean_posts", "acct_vlm_posts",
        "fashion_visual_style", "fashion_copy_strategy", "fashion_cta_type",
        "posted_year", "post_age_days", "language", "is_english",
        "sentimental_goal", "image_category", "has_text_overlay_int",
        "is_professional_int", "quality_score", "mood", "word_count", "hashtag_count",
        "has_question_mark", "caption_clean_filled", "hashtags", "image_description",
    ]].copy()
    meta["creator_tier"] = assign_creator_tier_series(meta["followers"])
    meta["language_group"] = np.where(meta["is_english"] == 1, "English", "Non-English")

    # Strictly causal backward-in-time sequential cadence within author_id_hash
    tmp = pd.DataFrame({
        "orig_idx": raw.index,
        "author_id_hash": raw["author_id_hash"].values,
        "posted_dt": pd.to_datetime(raw["posted_at"], utc=True),
        "code": raw["code"].values,
        "fmt": raw["media_type_label"].values,
        "goal": raw["sentimental_goal"].values,
        "cat": raw["image_category"].values,
        "tov": raw["has_text_overlay_int"].values.astype(float),
        "wc": np.log1p(raw["word_count"].clip(lower=0).values.astype(float)),
        "qual": raw["quality_score"].values.astype(float),
        "hc": raw["hashtag_count"].values.astype(float),
    }).sort_values(["author_id_hash", "posted_dt", "code"]).reset_index(drop=True)

    n = len(tmp)
    seq_idx = np.zeros(n, dtype=float)
    days_prev = np.full(n, np.nan, dtype=float)
    prior_7d = np.zeros(n, dtype=float)
    prior_30d = np.zeros(n, dtype=float)
    prior_90d = np.zeros(n, dtype=float)
    fmt_run = np.ones(n, dtype=float)
    fmt_sw = np.zeros(n, dtype=float)
    goal_sw = np.zeros(n, dtype=float)
    cat_sw = np.zeros(n, dtype=float)
    prior_same_fmt_share = np.full(n, 0.5, dtype=float)
    prior_goal_nov = np.full(n, 0.5, dtype=float)
    prior_cat_nov = np.full(n, 0.5, dtype=float)
    delta_tov = np.zeros(n, dtype=float)
    delta_wc = np.zeros(n, dtype=float)
    delta_qual = np.zeros(n, dtype=float)
    delta_hc = np.zeros(n, dtype=float)
    prior_mean_gap = np.full(n, np.nan, dtype=float)

    for _, grp_idx in tmp.groupby("author_id_hash", sort=False).indices.items():
        times = tmp.loc[grp_idx, "posted_dt"].values.astype("datetime64[s]").astype(np.int64)
        fmts = tmp.loc[grp_idx, "fmt"].values
        goals = tmp.loc[grp_idx, "goal"].values
        cats = tmp.loc[grp_idx, "cat"].values
        tovs = tmp.loc[grp_idx, "tov"].values
        wcs = tmp.loc[grp_idx, "wc"].values
        quals = tmp.loc[grp_idx, "qual"].values
        hcs = tmp.loc[grp_idx, "hc"].values

        run = 1
        gaps_so_far = []
        for k in range(len(grp_idx)):
            i = grp_idx[k]
            seq_idx[i] = k
            if k > 0:
                gap_d = max((times[k] - times[k - 1]) / 86400.0, 0.0)
                days_prev[i] = gap_d
                if gaps_so_far:
                    prior_mean_gap[i] = float(np.mean(gaps_so_far))
                gaps_so_far.append(gap_d)
                diffs = times[k] - times[:k]
                prior_7d[i] = float(np.sum(diffs <= 7 * 86400))
                prior_30d[i] = float(np.sum(diffs <= 30 * 86400))
                prior_90d[i] = float(np.sum(diffs <= 90 * 86400))
                if fmts[k] == fmts[k - 1]:
                    run += 1
                    fmt_sw[i] = 0.0
                else:
                    run = 1
                    fmt_sw[i] = 1.0
                fmt_run[i] = float(run)
                goal_sw[i] = float(goals[k] != goals[k - 1])
                cat_sw[i] = float(cats[k] != cats[k - 1])
                prior_same_fmt_share[i] = float(np.mean(fmts[:k] == fmts[k]))
                prior_goal_nov[i] = float(1.0 - np.mean(goals[:k] == goals[k]))
                prior_cat_nov[i] = float(1.0 - np.mean(cats[:k] == cats[k]))
                delta_tov[i] = float(tovs[k] - np.mean(tovs[:k]))
                delta_wc[i] = float(wcs[k] - np.mean(wcs[:k]))
                delta_qual[i] = float(quals[k] - np.mean(quals[:k]))
                delta_hc[i] = float(hcs[k] - np.mean(hcs[:k]))

    cad = pd.DataFrame({
        "orig_idx": tmp["orig_idx"].values,
        "seq_post_idx": seq_idx,
        "log_seq_post_idx": np.log1p(seq_idx),
        "is_first_observed_post": (seq_idx == 0).astype(float),
        "log_days_since_prev": np.log1p(np.nan_to_num(days_prev, nan=14.0)),
        "gap_vs_prior_mean_ratio": np.log1p(np.nan_to_num(days_prev, nan=14.0)) - np.log1p(np.nan_to_num(prior_mean_gap, nan=14.0)),
        "prior_posts_7d": prior_7d,
        "log_prior_posts_7d": np.log1p(prior_7d),
        "prior_posts_30d": prior_30d,
        "log_prior_posts_30d": np.log1p(prior_30d),
        "log_prior_posts_90d": np.log1p(prior_90d),
        "cadence_burst_ratio": (prior_7d + 0.25) / ((prior_30d / 4.2857) + 0.5),
        "format_run_length": fmt_run,
        "log_format_run_length": np.log1p(fmt_run),
        "format_switched": fmt_sw,
        "goal_switched": goal_sw,
        "cat_switched": cat_sw,
        "prior_same_format_share": prior_same_fmt_share,
        "prior_goal_novelty": prior_goal_nov,
        "prior_cat_novelty": prior_cat_nov,
        "delta_text_overlay_vs_prior": delta_tov,
        "delta_word_count_vs_prior": delta_wc,
        "delta_quality_vs_prior": delta_qual,
        "delta_hashtag_vs_prior": delta_hc,
    }).set_index("orig_idx").loc[raw.index]

    for c in cad.columns:
        df[c] = cad[c].values

    creator_ctx = pd.DataFrame(index=raw.index)
    creator_ctx["has_followers"] = raw["followers"].notna().astype(float)
    creator_ctx["log_followers_filled"] = np.log1p(raw["followers"].fillna(raw["followers"].median()).clip(lower=0).astype(float))
    creator_ctx["author_is_verified_int"] = raw["author_is_verified"].astype(float)
    creator_ctx["log_acct_total_clean_posts"] = np.log1p(raw["acct_total_clean_posts"].astype(float))
    creator_ctx["log_acct_vlm_posts"] = np.log1p(raw["acct_vlm_posts"].astype(float))

    fashion_leak = pd.DataFrame(index=raw.index)
    fashion_leak["fashion_visual_style"] = raw["fashion_visual_style"].fillna("Not_Fashion_Tagged").astype(str)
    fashion_leak["fashion_copy_strategy"] = raw["fashion_copy_strategy"].fillna("Not_Fashion_Tagged").astype(str)
    fashion_leak["fashion_cta_type"] = raw["fashion_cta_type"].fillna("Not_Fashion_Tagged").astype(str)

    assert not set(df.columns).intersection(BLACKLIST_COLS), "Blacklisted column found in X!"
    assert not set(df.columns).intersection(COVERT_LEAKAGE_COLS), "Covert leakage found in primary X!"
    return df, text_streams, creator_ctx, fashion_leak, meta


def build_single_request_features(payload: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Build exact 1-row modeling DataFrame + text streams from a live FastAPI prediction payload."""
    from features import MOOD_CLUSTER_MAP
    cap = str(payload.get("caption") or "").strip()
    img_desc = str(payload.get("image_description") or "").strip()
    raw_tags = payload.get("hashtags") or []
    if isinstance(raw_tags, list):
        clean_tags = [str(t).strip().lstrip("#") for t in raw_tags if str(t).strip()]
        tags_str = str(["#" + t for t in clean_tags]) if clean_tags else "[]"
        n_tags = len(clean_tags)
    else:
        tags_str = str(raw_tags)
        n_tags = len([t for t in tags_str.split() if t.strip()])

    words = [w for w in re.split(r"\s+", cap) if w]
    emoji_cnt = sum(1 for ch in cap if ord(ch) > 0x2600)
    is_pro = int(bool(payload.get("is_professional", False)))
    has_ov = int(bool(payload.get("has_text_overlay", False)))
    qual = float(payload.get("quality_score", 7.0))
    fmt = str(payload.get("media_type_label", "Carousel"))
    mood_val = str(payload.get("mood", "informative"))
    mood_cl = payload.get("mood_cluster") or MOOD_CLUSTER_MAP.get(mood_val.lower(), "Informational / Functional")
    score = (2 if is_pro else 0) + (1 if has_ov else 0) + (2 if qual >= 8.0 else (1 if qual >= 7.0 else 0)) + (1 if fmt in ("Video/Reel", "Carousel") else 0)
    editing = payload.get("editing_level") or ("3_High_Production_Editorial" if score >= 4 or (is_pro and qual >= 8.0) else ("2_Styled_Graphic_Edited" if score >= 2 or has_ov or fmt == "Carousel" else "1_Raw_UGC_Minimal"))

    row = pd.DataFrame([{
        "media_type_label": fmt,
        "sentimental_goal": str(payload.get("sentimental_goal", "Informational_Guide")),
        "mood": mood_val,
        "mood_cluster": mood_cl,
        "editing_level": editing,
        "image_category": str(payload.get("image_category", "infographic")),
        "image_subcategory": str(payload.get("image_subcategory", "Unknown")),
        "language": str(payload.get("language", "en")),
        "is_english": int(str(payload.get("language", "en")).lower() == "en"),
        "is_professional_int": is_pro,
        "has_text_overlay_int": has_ov,
        "quality_score": qual,
        "word_count": len(words),
        "caption_char_len": len(cap),
        "hashtag_count": n_tags,
        "emoji_count": emoji_cnt,
        "has_question_mark": int("?" in cap),
        "has_exclamation": int("!" in cap),
        "has_mention": int(bool(re.search(r"@\w+", cap))),
        "post_age_days": float(payload.get("post_age_days", 30.0)),
        "posted_year": int(payload.get("posted_year", 2026)),
        "posted_month": int(payload.get("posted_month", 2)),
        "posted_dayofweek": int(payload.get("posted_dayofweek", 2)),
        "posted_hour_utc": int(payload.get("posted_hour_utc", 15)),
        "is_weekend": int(int(payload.get("posted_dayofweek", 2)) in (5, 6)),
        "caption_clean_filled": cap,
        "image_description": img_desc,
        "hashtags": tags_str,
    }])
    df, text_streams = _extract_core_features_from_raw(row)

    # Neutral operational cadence defaults for prospective pre-publish drafts
    seq_idx = float(payload.get("seq_post_idx", 5.0))
    days_prev = float(payload.get("days_since_prev_post", 5.0))
    p7 = float(payload.get("prior_posts_7d", 1.0))
    p30 = float(payload.get("prior_posts_30d", 4.0))
    p90 = float(payload.get("prior_posts_90d", 10.0))
    frun = float(payload.get("format_run_length", 1.0))
    fsw = float(bool(payload.get("format_switched", True)))

    df["seq_post_idx"] = seq_idx
    df["log_seq_post_idx"] = np.log1p(seq_idx)
    df["is_first_observed_post"] = float(seq_idx == 0)
    df["log_days_since_prev"] = np.log1p(max(days_prev, 0.0))
    df["gap_vs_prior_mean_ratio"] = 0.0
    df["prior_posts_7d"] = p7
    df["log_prior_posts_7d"] = np.log1p(p7)
    df["prior_posts_30d"] = p30
    df["log_prior_posts_30d"] = np.log1p(p30)
    df["log_prior_posts_90d"] = np.log1p(p90)
    df["cadence_burst_ratio"] = (p7 + 0.25) / ((p30 / 4.2857) + 0.5)
    df["format_run_length"] = frun
    df["log_format_run_length"] = np.log1p(frun)
    df["format_switched"] = fsw
    df["goal_switched"] = 1.0
    df["cat_switched"] = 1.0
    df["prior_same_format_share"] = 0.40
    df["prior_goal_novelty"] = 0.65
    df["prior_cat_novelty"] = 0.65
    df["delta_text_overlay_vs_prior"] = float(has_ov) - 0.50
    df["delta_word_count_vs_prior"] = float(df["log_word_count"].iloc[0]) - 3.0
    df["delta_quality_vs_prior"] = qual - 7.0
    df["delta_hashtag_vs_prior"] = float(df["hashtag_count"].iloc[0]) - 5.0
    return df, text_streams


class FoldSafeMultimodalExtractor(BaseEstimator, TransformerMixin):
    """Fits TF-IDF + TruncatedSVD strictly inside training folds (or production corpus)."""

    def __init__(self, n_svd_cap: int = 16, n_svd_img: int = 16, n_svd_tag: int = 10, random_state: int = 42):
        self.n_svd_cap = n_svd_cap
        self.n_svd_img = n_svd_img
        self.n_svd_tag = n_svd_tag
        self.random_state = random_state

    def fit(self, text_streams_train: Dict[str, np.ndarray]) -> "FoldSafeMultimodalExtractor":
        self.vec_joint_ = TfidfVectorizer(max_features=6000, stop_words="english", min_df=3, sublinear_tf=True)
        self.vec_joint_.fit(np.concatenate([text_streams_train["caption"], text_streams_train["image_desc"]]))

        self.vec_cap_ = TfidfVectorizer(max_features=5000, min_df=3, sublinear_tf=True, ngram_range=(1, 2))
        self.svd_cap_ = TruncatedSVD(n_components=self.n_svd_cap, random_state=self.random_state)
        self.svd_cap_.fit(self.vec_cap_.fit_transform(text_streams_train["caption"]))

        self.vec_img_ = TfidfVectorizer(max_features=5000, stop_words="english", min_df=3, sublinear_tf=True, ngram_range=(1, 2))
        self.svd_img_ = TruncatedSVD(n_components=self.n_svd_img, random_state=self.random_state)
        self.svd_img_.fit(self.vec_img_.fit_transform(text_streams_train["image_desc"]))

        self.vec_tag_ = TfidfVectorizer(max_features=3000, min_df=3, sublinear_tf=True, ngram_range=(1, 1))
        self.svd_tag_ = TruncatedSVD(n_components=self.n_svd_tag, random_state=self.random_state)
        self.svd_tag_.fit(self.vec_tag_.fit_transform(text_streams_train["hashtags"]))
        return self

    def transform(
        self,
        text_streams_sub: Dict[str, np.ndarray],
        authors_sub: Optional[np.ndarray] = None,
        posted_at_sub: Optional[np.ndarray] = None,
        codes_sub: Optional[np.ndarray] = None,
        include_novelty: bool = True,
    ) -> pd.DataFrame:
        c_j = self.vec_joint_.transform(text_streams_sub["caption"])
        i_j = self.vec_joint_.transform(text_streams_sub["image_desc"])
        cn = np.asarray(c_j.multiply(c_j).sum(axis=1)).ravel()
        inm = np.asarray(i_j.multiply(i_j).sum(axis=1)).ravel()
        dot = np.asarray(c_j.multiply(i_j).sum(axis=1)).ravel()
        denom = np.sqrt(cn * inm)
        cos = np.where(denom > 1e-12, dot / denom, 0.0)

        s_cap = self.svd_cap_.transform(self.vec_cap_.transform(text_streams_sub["caption"]))
        s_img = self.svd_img_.transform(self.vec_img_.transform(text_streams_sub["image_desc"]))
        s_tag = self.svd_tag_.transform(self.vec_tag_.transform(text_streams_sub["hashtags"]))

        feats: Dict[str, Any] = {
            "caption_image_cosine": cos,
            "caption_image_cosine_sq": cos ** 2,
        }

        if include_novelty:
            n = len(cos)
            cap_nov = np.full(n, 0.5, dtype=float)
            img_nov = np.full(n, 0.5, dtype=float)
            if authors_sub is not None and posted_at_sub is not None and codes_sub is not None and n > 1:
                order_df = pd.DataFrame({
                    "pos": np.arange(n),
                    "author": authors_sub,
                    "dt": pd.to_datetime(posted_at_sub, utc=True),
                    "code": codes_sub,
                }).sort_values(["author", "dt", "code"])
                for _, grp in order_df.groupby("author", sort=False):
                    idxs = grp["pos"].values
                    if len(idxs) < 2:
                        continue
                    c_cum = np.zeros(s_cap.shape[1], dtype=np.float64)
                    i_cum = np.zeros(s_img.shape[1], dtype=np.float64)
                    for k, ri in enumerate(idxs):
                        if k > 0:
                            cm, im = c_cum / k, i_cum / k
                            d1 = np.linalg.norm(s_cap[ri]) * np.linalg.norm(cm)
                            d2 = np.linalg.norm(s_img[ri]) * np.linalg.norm(im)
                            cap_nov[ri] = 1.0 - (np.dot(s_cap[ri], cm) / d1) if d1 > 1e-12 else 0.5
                            img_nov[ri] = 1.0 - (np.dot(s_img[ri], im) / d2) if d2 > 1e-12 else 0.5
                        c_cum += s_cap[ri]
                        i_cum += s_img[ri]
            feats["prior_caption_svd_novelty"] = cap_nov
            feats["prior_image_svd_novelty"] = img_nov

        for j in range(s_cap.shape[1]):
            feats[f"svd_cap_{j:02d}"] = s_cap[:, j]
        for j in range(s_img.shape[1]):
            feats[f"svd_img_{j:02d}"] = s_img[:, j]
        for j in range(s_tag.shape[1]):
            feats[f"svd_tag_{j:02d}"] = s_tag[:, j]
        return pd.DataFrame(feats)


def compute_oof_target_encoding(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    y_bin_train: np.ndarray,
    y_reg_train: np.ndarray,
    cols: List[str],
    groups_train: np.ndarray,
    smoothing: float = 35.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Leakage-free GroupKFold smoothed target encoding with exportable val mapping."""
    tr_out = pd.DataFrame(index=train_df.index)
    va_out = pd.DataFrame(index=val_df.index)
    maps: Dict[str, Any] = {"prior_bin": float(np.mean(y_bin_train)), "prior_reg": float(np.mean(y_reg_train)), "cols": {}}

    prior_bin, prior_reg = maps["prior_bin"], maps["prior_reg"]
    inner_splits = list(GroupKFold(n_splits=5).split(train_df, y_bin_train, groups=groups_train))

    for col in cols:
        tr_b = np.full(len(train_df), prior_bin, dtype=float)
        tr_r = np.full(len(train_df), prior_reg, dtype=float)
        for itr, iva in inner_splits:
            s_tr, s_va = train_df[col].iloc[itr], train_df[col].iloc[iva]
            sb = pd.DataFrame({"k": s_tr.values, "y": y_bin_train[itr]}).groupby("k")["y"].agg(["count", "mean"])
            enc_b = (sb["count"] * sb["mean"] + smoothing * prior_bin) / (sb["count"] + smoothing)
            tr_b[iva] = s_va.map(enc_b).fillna(prior_bin).values

            sr = pd.DataFrame({"k": s_tr.values, "y": y_reg_train[itr]}).groupby("k")["y"].agg(["count", "mean"])
            enc_r = (sr["count"] * sr["mean"] + smoothing * prior_reg) / (sr["count"] + smoothing)
            tr_r[iva] = s_va.map(enc_r).fillna(prior_reg).values

        sbf = pd.DataFrame({"k": train_df[col].values, "y": y_bin_train}).groupby("k")["y"].agg(["count", "mean"])
        enc_bf = ((sbf["count"] * sbf["mean"] + smoothing * prior_bin) / (sbf["count"] + smoothing)).to_dict()
        srf = pd.DataFrame({"k": train_df[col].values, "y": y_reg_train}).groupby("k")["y"].agg(["count", "mean"])
        enc_rf = ((srf["count"] * srf["mean"] + smoothing * prior_reg) / (srf["count"] + smoothing)).to_dict()

        tr_out[f"te_bin_{col}"] = tr_b
        va_out[f"te_bin_{col}"] = val_df[col].map(enc_bf).fillna(prior_bin).values
        tr_out[f"te_reg_{col}"] = tr_r
        va_out[f"te_reg_{col}"] = val_df[col].map(enc_rf).fillna(prior_reg).values
        maps["cols"][col] = {"bin": enc_bf, "reg": enc_rf}

    return tr_out, va_out, maps
