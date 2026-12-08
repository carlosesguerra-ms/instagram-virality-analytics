"""Pydantic v2 request/response contracts with Anti-Leakage strict field validation."""
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class ViralityPredictionRequest(BaseModel):
    """Pre-publish creative input schema (forbids post-publish outcomes & PII via extra='forbid')."""

    model_config = ConfigDict(extra="forbid")

    media_type_label: Literal["Video/Reel", "Carousel", "Photo"] = Field(..., description="Post delivery format")
    caption: str = Field(..., min_length=0, max_length=3000, description="Draft caption copy")
    hashtags: List[str] = Field(default_factory=list, description="Draft hashtags without leading #")
    image_description: str = Field(..., min_length=3, max_length=2000, description="VLM or creative brief visual description")
    has_text_overlay: bool = Field(False, description="Whether visual cover/slide has on-screen text hook")
    is_professional: bool = Field(False, description="Studio/high-production polish flag")
    quality_score: float = Field(7.0, ge=1.0, le=10.0, description="Visual aesthetic score (1-10)")
    mood: str = Field("informative", description="Editorial mood tag")
    mood_cluster: str = Field("Informational / Functional", description="Consolidated mood cluster")
    sentimental_goal: Literal[
        "Informational_Guide",
        "Promotional_Conversion",
        "Conversational_Hook",
        "Emotional_Storytelling",
        "High_Arousal_Excitement",
        "Aesthetic_Aspirational",
    ] = Field("Informational_Guide", description="Primary communicative goal")
    image_category: str = Field("infographic", description="Primary visual subject category")
    language: str = Field("en", description="ISO language code")
    creator_tier: Literal[
        "Nano (<10K)",
        "Micro (10K-100K)",
        "Macro (100K-1M)",
        "Mega (1M+)",
        "Unlinked_Followers",
    ] = Field("Nano (<10K)", description="Account tier for fairness threshold & reliability scoping")
    posted_month: int = Field(2, ge=1, le=12)
    posted_dayofweek: int = Field(2, ge=0, le=6)
    posted_hour_utc: int = Field(15, ge=0, le=23)
    post_age_days: float = Field(30.0, ge=0.0, le=3650.0, description="Reference maturity horizon (default 30d)")
    days_since_prev_post: float = Field(5.0, ge=0.0, le=365.0)
    prior_posts_7d: int = Field(1, ge=0, le=100)
    prior_posts_30d: int = Field(4, ge=0, le=400)
    format_run_length: int = Field(1, ge=1, le=100)
    format_switched: bool = Field(True)


class DriverAttribution(BaseModel):
    feature: str
    shap_log_odds: float
    direction: Literal["positive", "negative"]


class CounterfactualSuggestion(BaseModel):
    action: str
    new_probability: float
    delta_probability: float
    flips_to_viral: bool


class ViralityPredictionResponse(BaseModel):
    model_version: str
    viral_probability: float
    predicted_engagement_lift: float
    component_probabilities: Dict[str, float]
    decision_global: bool
    global_threshold: float
    creator_tier: str
    decision_fairness_mitigated: bool
    tier_mitigated_threshold: float
    tier_reliability_warning: str
    top_local_treeshap_drivers: List[DriverAttribution]
    counterfactual_recommendations: List[CounterfactualSuggestion]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    model_version: str
    leakage_firewall: str


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    cv_protocol: str
    roc_auc_5fold: float
    pr_auc_5fold: float
    global_threshold: float
    tier_mitigated_thresholds: Dict[str, float]
    intended_use: str
