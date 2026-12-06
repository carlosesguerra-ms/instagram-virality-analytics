"""Pre-publish feature definitions and domain taxonomies (Module 3 — Sprint 1)."""
import re
from typing import Dict
import pandas as pd

MOOD_CLUSTER_MAP: Dict[str, str] = {
    "cozy": "Calm / Intimate",
    "serene": "Calm / Intimate",
    "romantic": "Calm / Intimate",
    "rustic": "Calm / Intimate",
    "relaxed": "Calm / Intimate",
    "festive": "High-Energy / Excitement",
    "vibrant": "High-Energy / Excitement",
    "adventurous": "High-Energy / Excitement",
    "humorous": "High-Energy / Excitement",
    "friendly": "High-Energy / Excitement",
    "modern": "Sleek / Aspirational",
    "professional": "Sleek / Aspirational",
    "formal": "Sleek / Aspirational",
    "fashionable": "Sleek / Aspirational",
    "elegant": "Sleek / Aspirational",
    "dramatic": "Dramatic / Intrigue",
    "mysterious": "Dramatic / Intrigue",
    "historical": "Dramatic / Intrigue",
    "patriotic": "Dramatic / Intrigue",
    "informative": "Informational / Functional",
    "educational": "Informational / Functional",
    "functional": "Informational / Functional",
    "creative": "Informational / Functional",
}


def count_emojis(text: str) -> int:
    if not text:
        return 0
    return sum(1 for ch in text if ord(ch) > 0x2600)


def assign_editing_level(row: pd.Series) -> str:
    """Derive 3-tier ordinal production tier strictly from pre-publish visual attributes."""
    is_pro = bool(row["is_professional"]) if pd.notna(row.get("is_professional")) else False
    has_text = bool(row["has_text_overlay"]) if pd.notna(row.get("has_text_overlay")) else False
    q = float(row["quality_score"]) if pd.notna(row.get("quality_score")) else 6.0
    fmt = str(row.get("media_type_label", ""))
    fstyle = str(row["fashion_visual_style"]) if pd.notna(row.get("fashion_visual_style")) else ""

    score = (2 if is_pro else 0) + (1 if has_text else 0)
    score += 2 if q >= 8.0 else (1 if q >= 7.0 else 0)
    score += 1 if fmt in ("Video/Reel", "Carousel") else 0
    if fstyle in ("luxury-premium", "editorial-magazine"):
        score += 2
    elif fstyle in ("bold-graphic", "minimal-clean", "playful-colorful"):
        score += 1
    elif fstyle == "raw-authentic":
        score -= 1

    if score >= 4 or (is_pro and q >= 8.0):
        return "3_High_Production_Editorial"
    if score >= 2 or has_text or fmt == "Carousel":
        return "2_Styled_Graphic_Edited"
    return "1_Raw_UGC_Minimal"


def assign_sentimental_goal(row: pd.Series) -> str:
    """Classify communicative intent using mood, image category, CTA, and copy signals."""
    mood = str(row.get("mood", "")).lower() if pd.notna(row.get("mood")) else ""
    cat = str(row.get("image_category", "")).lower() if pd.notna(row.get("image_category")) else ""
    text = f"{row.get('caption', '')} {row.get('image_description', '')}".lower()
    copy_strat = str(row.get("fashion_copy_strategy", "")).lower()
    cta = str(row.get("fashion_cta_type", "")).lower() if pd.notna(row.get("fashion_cta_type")) else ""

    promo_kw = re.search(
        r"\b(book now|shop now|link in bio|discount|promo|offer|deal|ticket|price|buy|sale|dm us|reserve|limited time|voucher)\b",
        text,
    )
    info_kw = re.search(
        r"\b(guide|tips|how to|top \d+|itinerary|must visit|things to do|step by step|checklist|tutorial|review|price list|hours|address)\b",
        text,
    )
    engage_kw = ("?" in str(row.get("caption", ""))) or ("question-hook" in copy_strat) or (cta == "comment-engage")

    if cta in ("shop-now", "learn-more", "swipe-up", "visit-us", "download-app") or cat == "pricing" or ("urgency" in copy_strat) or promo_kw:
        return "Promotional_Conversion"
    if mood in ("informative", "educational", "functional") or cat in ("infographic", "itinerary", "poster") or ("benefit-led" in copy_strat) or info_kw:
        return "Informational_Guide"
    if engage_kw or (cat == "people_group" and "?" in str(row.get("caption", ""))):
        return "Conversational_Hook"
    if mood in ("festive", "vibrant", "adventurous", "humorous", "dramatic", "mysterious"):
        return "High_Arousal_Excitement"
    if mood in ("cozy", "romantic", "rustic", "relaxed", "friendly") or ("storytelling" in copy_strat):
        return "Emotional_Storytelling"
    return "Aesthetic_Aspirational"


def build_prepublish_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer pre-publish temporal, caption syntax, and visual taxonomy features."""
    out = df.copy()
    posted_dt = pd.to_datetime(out["posted_at"], utc=True, errors="coerce")
    scraped_dt = pd.to_datetime(out["scraped_at"], utc=True, errors="coerce")
    out["post_age_days"] = ((scraped_dt - posted_dt).dt.total_seconds() / 86400.0).round(2)
    out["posted_year"] = posted_dt.dt.year.astype("Int64")
    out["posted_month"] = posted_dt.dt.month.astype("Int64")
    out["posted_dayofweek"] = posted_dt.dt.dayofweek.astype("Int64")
    out["posted_hour_utc"] = posted_dt.dt.hour.astype("Int64")
    out["is_weekend"] = posted_dt.dt.dayofweek.isin([5, 6]).astype(int)

    cap_str = out["caption"].fillna("").astype(str)
    out["caption_clean_filled"] = out["caption_clean"].fillna("").astype(str)
    out["caption_char_len"] = cap_str.str.len()
    out["hashtag_count"] = out["hashtags"].apply(
        lambda x: len(x) if hasattr(x, "__len__") and not isinstance(x, str) else 0
    )
    out["has_question_mark"] = cap_str.str.contains(r"\?", regex=True).astype(int)
    out["has_exclamation"] = cap_str.str.contains(r"!", regex=True).astype(int)
    out["has_mention"] = cap_str.str.contains(r"@\w+", regex=True).astype(int)
    out["emoji_count"] = cap_str.apply(count_emojis)
    out["is_english"] = (out["language"] == "en").astype(int)
    out["is_professional_int"] = out["is_professional"].astype(int)
    out["has_text_overlay_int"] = out["has_text_overlay"].astype(int)

    out["mood_cluster"] = out["mood"].map(MOOD_CLUSTER_MAP).fillna("Other")
    out["editing_level"] = out.apply(assign_editing_level, axis=1)
    out["sentimental_goal"] = out.apply(assign_sentimental_goal, axis=1)
    return out
