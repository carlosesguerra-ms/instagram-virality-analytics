"""Module 3 (Sprint 1): Reproducible ETL, LOO Normalization & Anti-Leakage Firewall."""
import os
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd

from anonymizer import DIRECT_PII_COLUMNS, anonymize_dataframe
from audit_logger import PrivacyAuditLogger
from features import build_prepublish_features

FORBIDDEN_LEAKAGE_COLUMNS = frozenset({
    "likes", "comments_count", "views", "er_by_followers", "like_comment_sum",
    "loo_baseline_likes", "loo_baseline_comments_count",
    "lift_ratio_likes", "lift_log_likes", "lift_log_comments_count", "lift_log_views",
    "engagement_lift_composite", "loo_std_lift", "engagement_z_score_loo",
    "format_rank_pct", "is_viral_format_top20", "is_viral_global_top20", "virality_tier",
    "username", "full_name", "bio", "profile_pic_url",
    "location_name", "location_lat", "location_lng", "post_age_days", "scraped_at",
})

PRE_PUBLISH_CORE_COLUMNS = frozenset({
    "media_type_label", "posted_dayofweek", "posted_hour_utc", "is_weekend",
    "word_count", "caption_char_len", "hashtag_count", "emoji_count",
    "has_question_mark", "has_exclamation", "has_mention", "is_english",
    "is_professional_int", "has_text_overlay_int", "quality_score",
    "editing_level", "mood_cluster", "sentimental_goal",
})

MEDIA_TYPE_MAP = {1: "Photo", 2: "Video/Reel", 8: "Carousel"}

EXPORT_SCHEMA_COLUMNS = [
    "code", "post_url", "author_id_hash", "posted_at", "scraped_at",
    "post_age_days", "posted_year", "posted_month", "posted_dayofweek",
    "posted_hour_utc", "is_weekend", "media_type_label", "language", "is_english",
    "acct_total_clean_posts", "acct_vlm_posts", "is_active_variance_acct",
    "likes", "comments_count", "views", "followers", "er_by_followers",
    "author_is_verified", "loo_baseline_likes", "loo_baseline_comments_count",
    "lift_ratio_likes", "lift_log_likes", "lift_log_comments_count", "lift_log_views",
    "engagement_lift_composite", "loo_std_lift", "engagement_z_score_loo",
    "format_rank_pct", "is_viral_format_top20", "is_viral_global_top20", "virality_tier",
    "is_professional_int", "has_text_overlay_int", "quality_score",
    "editing_level", "mood", "mood_cluster", "sentimental_goal",
    "image_category", "image_subcategory", "image_description",
    "fashion_visual_style", "fashion_copy_strategy", "fashion_cta_type",
    "word_count", "caption_char_len", "hashtag_count", "emoji_count",
    "has_question_mark", "has_exclamation", "has_mention",
    "hashtags", "caption_clean_filled",
]


def resolve_data_dir() -> Path:
    """Locate the project data directory across Docker (/app/data) or Capstone Workspace."""
    env_dir = os.environ.get("CAPSTONE_DATA_DIR")
    if env_dir and Path(env_dir).exists():
        return Path(env_dir)
    repo_data = Path(__file__).resolve().parents[1] / "data"
    if (repo_data / "raw" / "ig_posts.parquet").exists():
        return repo_data
    workspace_data = Path(__file__).resolve().parents[3] / "data"
    if (workspace_data / "raw" / "ig_posts.parquet").exists():
        return workspace_data
    return repo_data


def stage1_filter_and_join(posts_df: pd.DataFrame, users_df: pd.DataFrame) -> pd.DataFrame:
    """Filter valid 2022-2026 non-spam non-duplicate rows and join creator profiles."""
    df = posts_df.copy()
    dt = pd.to_datetime(df["posted_at"], utc=True, errors="coerce")
    df["posted_year"] = dt.dt.year
    mask = (
        dt.notna()
        & (df["posted_year"] >= 2022)
        & (df["posted_year"] <= 2026)
        & (df["is_spam"] != True)
        & (df["is_duplicate"] != True)
    )
    clean = df.loc[mask].copy()

    user_cols = [c for c in ["username", "followers", "following", "post_count", "is_verified", "is_private"] if c in users_df.columns]
    u = users_df[user_cols].drop_duplicates(subset=["username"]).rename(
        columns={"post_count": "author_post_count", "is_verified": "author_is_verified", "is_private": "author_is_private"}
    )
    merged = clean.merge(u, on="username", how="left")
    merged["post_url"] = "https://www.instagram.com/p/" + merged["code"].astype(str) + "/"
    merged["media_type_label"] = merged["media_type"].map(MEDIA_TYPE_MAP).fillna("Other")
    merged["like_comment_sum"] = merged["likes"].fillna(0) + merged["comments_count"].fillna(0)
    merged["er_by_followers"] = np.where(
        merged["followers"].notna() & (merged["followers"] > 0),
        merged["like_comment_sum"] / merged["followers"],
        np.nan,
    )
    return merged


def stage2_deduplicate_carousels(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse multi-slide Carousels (_1, _2, ...) to 1 row = 1 unique Instagram post."""
    work = clean_df.copy()
    work["base_code"] = work["code"].astype(str).str.replace(r"_\d+$", "", regex=True)
    work["has_vlm"] = work["is_professional"].notna() & work["mood"].notna()
    dedup = (
        work.sort_values(
            by=["has_vlm", "fashion_visual_style", "caption_clean", "code"],
            ascending=[False, False, False, True],
            na_position="last",
        )
        .drop_duplicates(subset=["base_code"], keep="first")
        .drop_duplicates(subset=["username", "posted_at", "likes", "comments_count"], keep="first")
        .copy()
    )
    return dedup


def compute_loo_account_baselines(dedup_df: pd.DataFrame, min_posts: int = 5) -> pd.DataFrame:
    """Compute strict Leave-One-Out (j != i) creator baselines over >=5 clean posts."""
    vc = dedup_df["username"].value_counts()
    c5 = dedup_df[dedup_df["username"].isin(vc[vc >= min_posts].index)].copy()
    c5["acct_total_clean_posts"] = c5["username"].map(vc).astype(int)
    c5["acct_likes_std"] = c5.groupby("username")["likes"].transform("std").fillna(0.0)
    c5["is_active_variance_acct"] = c5["acct_likes_std"] > 0

    for col in ("likes", "comments_count"):
        c5[f"log_{col}"] = np.log1p(c5[col].clip(lower=0))
        grp = c5.groupby("username")[f"log_{col}"]
        cnt = grp.transform("count")
        tot = grp.transform("sum")
        c5[f"loo_baseline_log_{col}"] = (tot - c5[f"log_{col}"]) / (cnt - 1)
        c5[f"loo_baseline_{col}"] = np.expm1(c5[f"loo_baseline_log_{col}"])
        c5[f"lift_log_{col}"] = c5[f"log_{col}"] - c5[f"loo_baseline_log_{col}"]
        c5[f"lift_ratio_{col}"] = (c5[col].clip(lower=0) + 1.0) / (c5[f"loo_baseline_{col}"].clip(lower=0) + 1.0)

    c5["engagement_lift_composite"] = 0.70 * c5["lift_log_likes"] + 0.30 * c5["lift_log_comments_count"]

    lift_vals = c5["engagement_lift_composite"].values
    loo_mean = np.zeros(len(c5), dtype=float)
    loo_std = np.zeros(len(c5), dtype=float)
    for idxs in c5.groupby("username").indices.values():
        arr = lift_vals[idxs]
        n = len(arr)
        s, s2 = arr.sum(), (arr ** 2).sum()
        m_other = (s - arr) / (n - 1)
        var_other = np.maximum(0.0, ((s2 - arr ** 2) - (n - 1) * (m_other ** 2)) / max(1, n - 2))
        loo_mean[idxs] = m_other
        loo_std[idxs] = np.sqrt(var_other)
    c5["loo_std_lift"] = loo_std
    c5["engagement_z_score_loo"] = (c5["engagement_lift_composite"] - loo_mean) / np.clip(loo_std, 0.15, None)

    views_num = pd.to_numeric(c5["views"], errors="coerce")
    c5["log_views"] = np.where(views_num.notna() & (views_num > 0), np.log1p(views_num), np.nan)
    has_v = c5["log_views"].notna()
    c5["lift_log_views"] = np.nan
    if has_v.any():
        v_sub = c5.loc[has_v, ["username", "log_views"]]
        v_cnt = v_sub.groupby("username")["log_views"].transform("count")
        v_tot = v_sub.groupby("username")["log_views"].transform("sum")
        loo_v = np.where(v_cnt >= 2, (v_tot - v_sub["log_views"]) / (v_cnt - 1), np.nan)
        c5.loc[has_v, "lift_log_views"] = v_sub["log_views"] - loo_v
    return c5


def stage4_slice_targets_and_anonymize(c5_df: pd.DataFrame) -> Tuple[pd.DataFrame, list]:
    """Filter VLM-annotated cohort, assign format-stratified virality targets, strip PII."""
    final_df = c5_df[c5_df["has_vlm"]].copy().reset_index(drop=True)
    final_df["code"] = final_df["base_code"]
    final_df["post_url"] = "https://www.instagram.com/p/" + final_df["code"].astype(str) + "/"
    vlm_vc = final_df["username"].value_counts()
    final_df["acct_vlm_posts"] = final_df["username"].map(vlm_vc).astype(int)

    final_df["format_rank_pct"] = final_df.groupby("media_type_label")["engagement_lift_composite"].rank(pct=True)
    final_df["is_viral_format_top20"] = (final_df["format_rank_pct"] >= 0.80).astype(int)
    global_p80 = final_df["engagement_lift_composite"].quantile(0.80)
    final_df["is_viral_global_top20"] = (final_df["engagement_lift_composite"] >= global_p80).astype(int)
    final_df["virality_tier"] = pd.cut(
        final_df["format_rank_pct"],
        bins=[0.0, 0.50, 0.80, 0.95, 1.01],
        right=False,
        labels=["1_Below_Median", "2_Above_Median", "3_High_Reach_80_95", "4_Breakout_Viral_Top5"],
    ).astype(str)

    final_df = build_prepublish_features(final_df)
    anon_df, dropped_pii = anonymize_dataframe(final_df, username_col="username", drop_cols=DIRECT_PII_COLUMNS)
    ordered_cols = [c for c in EXPORT_SCHEMA_COLUMNS if c in anon_df.columns]
    return anon_df[ordered_cols].copy(), dropped_pii


def assert_leakage_firewall(feature_cols) -> None:
    """Raise ValueError if any post-publish outcome or PII column enters model predictors."""
    overlap = set(feature_cols).intersection(FORBIDDEN_LEAKAGE_COLUMNS)
    if overlap:
        raise ValueError(f"Anti-leakage firewall breach detected: {sorted(overlap)}")


def run_end_to_end_pipeline(write_staging_parquet: bool = False) -> Dict[str, object]:
    """Execute the complete Module 3 pipeline with Privacy Audit Logging."""
    assert_leakage_firewall(PRE_PUBLISH_CORE_COLUMNS)
    data_dir = resolve_data_dir()
    audit = PrivacyAuditLogger()

    posts_path = data_dir / "raw" / "ig_posts.parquet"
    users_path = data_dir / "raw" / "ig_users.parquet"
    posts_df = pd.read_parquet(posts_path)
    users_df = pd.read_parquet(users_path)
    audit.log_event(
        stage="stage1_extract",
        action="read_raw_snapshots",
        input_rows=len(posts_df),
        output_rows=len(posts_df),
        source_path=posts_path,
        details={"raw_posts_cols": posts_df.shape[1], "raw_users_rows": len(users_df)},
    )

    clean_df = stage1_filter_and_join(posts_df, users_df)
    audit.log_event(
        stage="stage2_filter_join",
        action="temporal_spam_dup_filter_and_user_join",
        input_rows=len(posts_df),
        output_rows=len(clean_df),
        details={"unique_creators": int(clean_df["username"].nunique())},
    )

    dedup_df = stage2_deduplicate_carousels(clean_df)
    c5_df = compute_loo_account_baselines(dedup_df, min_posts=5)
    audit.log_event(
        stage="stage3_dedup_and_loo",
        action="carousel_deduplication_and_loo_baselines",
        input_rows=len(clean_df),
        output_rows=len(c5_df),
        details={"dedup_unique_posts": len(dedup_df), "multi_post_creators": int(c5_df["username"].nunique())},
    )

    final_df, dropped_pii = stage4_slice_targets_and_anonymize(c5_df)
    out_parquet = data_dir / "final" / "capstone_instagram_final.parquet"
    if write_staging_parquet or not out_parquet.exists():
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        final_df.to_parquet(out_parquet, index=False)

    audit.log_event(
        stage="stage4_anonymize_and_export",
        action="vlm_slice_sha256_anonymization_and_firewall",
        input_rows=len(c5_df),
        output_rows=len(final_df),
        pii_columns_dropped=dropped_pii,
        target_path=out_parquet,
        details={"unique_hashed_authors": int(final_df["author_id_hash"].nunique()), "output_cols": final_df.shape[1]},
    )

    return {
        "raw_posts": len(posts_df),
        "raw_users": len(users_df),
        "clean_2022_2026": len(clean_df),
        "dedup_unique": len(dedup_df),
        "c5_multi_post": len(c5_df),
        "final_rows": len(final_df),
        "final_cols": int(final_df.shape[1]),
        "unique_hashed_authors": int(final_df["author_id_hash"].nunique()),
        "dropped_pii": dropped_pii,
        "output_parquet": str(out_parquet),
    }


if __name__ == "__main__":
    summary = run_end_to_end_pipeline(write_staging_parquet=False)
    print("Pipeline Run Summary:", summary)
