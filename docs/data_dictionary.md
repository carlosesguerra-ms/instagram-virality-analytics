# Preliminary Data Dictionary (Module 2 Baseline)

## 1. Raw Post Schema (`data/raw/ig_posts.parquet` - 105,511 rows, 58 columns)
- `id`, `code`: Platform media & shortcode identifiers. Slide suffixes cause 38,991 Carousel duplicates across 53,930 unique post shortcodes; deduplicated in Sprint 1.
- `username`: Creator handle; hashed to 12-char `acct_*` SHA-256 key at ingestion and dropped downstream.
- `likes`, `comments_count`, `views`: **Post-publish outcomes** (`views` non-null on 19,197 video/Reel rows only). Blocked from input features; used strictly to construct LOO normalized targets.
- `posted_at`, `scraped_at`: UTC timestamps used to derive `post_age_days` exposure controls and 2026 temporal split boundaries.
- `media_type`, `caption`, `hashtags`, `word_count`, `language`: Pre-publish format and text metadata.
- `quality_score` (40,370 non-null), `fashion_visual_style` (16,693 non-null), `has_text_overlay`, `mood`, `image_description`: Extracted visual cues subject to M3 missingness-vs-target leakage auditing before admission.

## 2. Raw User Schema (`data/raw/ig_users.parquet` - 121,278 rows, 10 columns)
- `followers`, `is_verified`, `is_private`: Used strictly to filter public accounts and construct Nano/Micro/Macro/Mega fairness tiers.
- `full_name`, `bio`, `profile_pic_url`: PII stripped immediately during Module 3 ingestion.
