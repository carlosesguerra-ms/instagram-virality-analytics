"""Module 3 (Sprint 1) Implementation Target: Ingestion, Pseudonymization & Anti-Leakage Firewall."""

FORBIDDEN_LEAKAGE_COLUMNS = frozenset({
    "likes", "comments_count", "views", "er_by_followers",
    "loo_baseline_likes", "loo_baseline_comments_count",
    "engagement_lift_composite", "is_viral_format_top20",
    "username", "full_name", "bio", "profile_pic_url",
    "location_lat", "location_lng",
})

PRE_PUBLISH_CORE_COLUMNS = frozenset({
    "media_type_label", "posted_dayofweek", "posted_hour_utc", "is_weekend",
    "word_count", "caption_char_len", "hashtag_count", "emoji_count",
    "has_question_mark", "has_exclamation", "has_mention", "is_english",
    "has_text_overlay_int", "editing_level", "mood_cluster", "sentimental_goal",
})


def run_pipeline_stub():
    """Placeholder entrypoint defined in Module 2 prior to Sprint 1 execution."""
    raise NotImplementedError("Scheduled for Module 3 (Sprint 1) implementation.")
