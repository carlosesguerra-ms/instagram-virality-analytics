"""Deterministic SHA-256 PII pseudonymization & caption scrubbing (Module 3 — Sprint 1)."""
import hashlib
import re
from typing import Iterable, List, Tuple
import pandas as pd

DIRECT_PII_COLUMNS: Tuple[str, ...] = (
    "username",
    "full_name",
    "bio",
    "profile_pic_url",
    "email",
    "phone",
    "location_name",
    "location_lat",
    "location_lng",
)

MENTION_PATTERN = re.compile(r"@[A-Za-z0-9._]+")
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_PATTERN = re.compile(r"\+?\d[\d\s().-]{7,}\d")


def hash_identifier(raw_value: str, salt: str = "", prefix: str = "acct_") -> str:
    """Convert raw creator username to an irreversible 12-char SHA-256 token."""
    payload = f"{salt}{raw_value}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:12]
    return f"{prefix}{digest}"


def scrub_text_pii(text: object) -> str:
    """Redact inline emails, phone numbers, and @mentions for compliance text exports."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", str(text))
    cleaned = PHONE_PATTERN.sub("[REDACTED_PHONE]", cleaned)
    cleaned = MENTION_PATTERN.sub("@USER_HANDLE", cleaned)
    return cleaned


def anonymize_dataframe(
    df: pd.DataFrame,
    username_col: str = "username",
    drop_cols: Iterable[str] = DIRECT_PII_COLUMNS,
    redact_caption: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """Pseudonymize creator keys via SHA-256 and drop all direct PII & geo coordinates."""
    out = df.copy()
    if username_col in out.columns and "author_id_hash" not in out.columns:
        out["author_id_hash"] = out[username_col].astype(str).apply(hash_identifier)

    if redact_caption and "caption_clean_filled" in out.columns:
        out["caption_clean_filled"] = out["caption_clean_filled"].apply(scrub_text_pii)

    dropped: List[str] = []
    for col in drop_cols:
        if col in out.columns:
            out.drop(columns=[col], inplace=True)
            dropped.append(col)
    return out, dropped
