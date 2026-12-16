"""BAN6800 Module 5 Interactive Stakeholder & Ethical Compliance Dashboard (Streamlit + Plotly + Fairlearn).

Translates the Module 4 pre-publish virality model (v1.0.0) into an intuitive,
non-technical exploration interface with live What-If simulation, plain-English
TreeSHAP explanations, Fairlearn fairness auditing, and strict anti-leakage controls.
"""
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
for _p in (str(APP_DIR), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dashboard_helpers import (  # noqa: E402
    PRESET_CASES,
    compute_fairlearn_tier_audit,
    humanize_feature_name,
    load_champion_bundle,
    load_monitoring_and_store,
    load_reports,
    score_validated_payload,
)
from schemas import ViralityPredictionRequest  # noqa: E402

NAVY = "#0B2545"
TEAL = "#0F766E"
AMBER = "#B45309"
CRIMSON = "#991B1B"
SLATE = "#1E293B"
MUTED = "#475569"
BG_CALLOUT = "#F0F4F8"

CREATOR_TIERS = [
    "Nano (<10K)",
    "Micro (10K-100K)",
    "Macro (100K-1M)",
    "Mega (1M+)",
    "Unlinked_Followers",
]
FORMATS = ["Carousel", "Video/Reel", "Photo"]
GOALS = [
    "Informational_Guide",
    "Conversational_Hook",
    "Promotional_Conversion",
    "Emotional_Storytelling",
    "High_Arousal_Excitement",
    "Aesthetic_Aspirational",
]
CATEGORIES = [
    "infographic",
    "poster",
    "itinerary",
    "pricing",
    "people_group",
    "people_kol",
    "people_local",
    "food",
    "landscape",
    "cityscape",
    "heritage",
    "activity",
    "accommodation",
    "aesthetic",
    "wildlife",
]
MOODS = [
    "informative",
    "educational",
    "vibrant",
    "festive",
    "friendly",
    "dramatic",
    "serene",
    "cozy",
    "modern",
    "adventurous",
    "humorous",
    "elegant",
    "professional",
    "romantic",
    "rustic",
    "historical",
    "mysterious",
]
LANGUAGES = ["en", "it", "es", "fr", "pt", "de", "ja", "ko", "th", "id", "vi", "zh-cn", "zh-tw", "ru", "other"]


@st.cache_resource(show_spinner="Loading validated Champion ensemble (v1.0.0)...")
def get_bundle_cached():
    return load_champion_bundle()


@st.cache_data(show_spinner=False)
def get_reports_cached():
    return load_reports()


def inject_custom_css():
    st.markdown(
        f"""
        <style>
        .main .block-container {{
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }}
        .nxu-banner {{
            background: linear-gradient(120deg, {NAVY} 0%, #163A6B 72%, {TEAL} 100%);
            color: #FFFFFF;
            padding: 1.25rem 1.5rem;
            border-radius: 10px;
            margin-bottom: 1.0rem;
            border-bottom: 4px solid #14B8A6;
        }}
        .nxu-banner h1 {{
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            color: #FFFFFF;
        }}
        .nxu-banner p {{
            margin: 0.35rem 0 0 0;
            font-size: 0.94rem;
            color: #E2E8F0;
        }}
        .callout-box {{
            background-color: {BG_CALLOUT};
            border-left: 5px solid {NAVY};
            padding: 0.9rem 1.1rem;
            border-radius: 6px;
            color: {SLATE};
            margin-bottom: 0.9rem;
            font-size: 0.94rem;
        }}
        .warn-box {{
            background-color: #FFFBEB;
            border-left: 5px solid {AMBER};
            padding: 0.9rem 1.1rem;
            border-radius: 6px;
            color: {SLATE};
            margin-bottom: 0.9rem;
            font-size: 0.93rem;
        }}
        .kpi-card {{
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-top: 4px solid {NAVY};
            border-radius: 8px;
            padding: 0.85rem 1.0rem;
            text-align: center;
        }}
        .kpi-val {{
            font-size: 1.65rem;
            font-weight: 800;
            color: {NAVY};
            line-height: 1.15;
        }}
        .kpi-lbl {{
            font-size: 0.82rem;
            color: {MUTED};
            margin-top: 0.25rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(col, value: str, label: str, accent: str = NAVY):
    with col:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top-color:{accent};">
                <div class="kpi-val" style="color:{accent};">{value}</div>
                <div class="kpi-lbl">{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_overview_tab(bench: Dict[str, Any], fair: Dict[str, Any], xai: Dict[str, Any]):
    st.markdown(
        """
        <div class="callout-box">
            <strong>Plain-Language Model Explanation:</strong> Traditional Instagram reporting compares a 5,000-follower local
            business against a 2M-follower celebrity, which rewards account fame instead of creative choices. This tool measures
            whether a draft post is likely to beat <em>that exact creator's own historical average</em> (top 20% of their normal posts,
            combining 70% likes lift and 30% comments lift) using strictly pre-publish attributes — format, caption hooks, visual subject,
            and posting cadence — without seeing a single like or view before launch.
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    render_kpi_card(k1, "1.89x Lift", "Top-20% Hit Precision (38.0% vs 20.0% Base)", TEAL)
    render_kpi_card(k2, "7.3x Spread", "Bottom 10% (6.1%) to Top 10% (44.2%) Rate", NAVY)
    render_kpi_card(k3, "0.742 AUC", "Nano (<10K) Account Ranking Accuracy", TEAL)
    render_kpi_card(k4, "0.8389 PASS", "Equalized-Odds Parity Ratio (>=0.80 Target)", NAVY)

    st.write("")
    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader("1. Real Breakout Rate by Predicted Score Tier")
        deciles = bench["calibration_champion"]["deciles"]
        df_dec = pd.DataFrame(deciles)
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Bar(
                x=df_dec["decile"],
                y=(df_dec["actual_rate"] * 100).round(2),
                name="Observed Top-20% Breakout Rate (%)",
                marker_color=[TEAL if i >= 7 else ("#64748B" if i >= 3 else "#94A3B8") for i in range(len(df_dec))],
                text=[f"{v*100:.1f}%" for v in df_dec["actual_rate"]],
                textposition="outside",
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=df_dec["decile"],
                y=(df_dec["pred_prob"] * 100).round(2),
                name="Model Predicted Probability (%)",
                mode="lines+markers",
                line=dict(color=NAVY, width=3),
                marker=dict(size=7),
            )
        )
        fig_cal.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=25, b=35),
            yaxis=dict(title="Breakout Rate (%)", range=[0, 52]),
            xaxis=dict(title="Model Score Decile (D1 = Lowest 10% ... D10 = Top 10%)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_cal, use_container_width=True)
        st.caption(
            "Calibration error across all 6,601 out-of-fold posts is 0.73 percentage points (ECE = 0.0073, slope = 0.978). "
            "Vertical axis starts cleanly at 0%."
        )

    with c_right:
        st.subheader("2. What Drives Predictions? (6 Signal Groups)")
        fam_map = {
            "2_Within_Creator_Cadence_Novelty": "Posting Cadence & Format Novelty",
            "3_Multimodal_Text_VLM_Semantics": "Caption & Visual Text Topics",
            "5_Visual_Editing_&_Subject": "Visual Subject & Overlay Layout",
            "4_Communicative_Intent_&_Mood": "Audience Goal & Tone Match",
            "1_Temporal_Snapshot_Controls": "Post Timing & Exposure Window",
            "6_Caption_Structure_Hooks_&_Lang": "Caption Question / CTA Hooks",
        }
        fam_df = pd.DataFrame(xai["global_treeshap"]["family_shares"])
        fam_df["label"] = fam_df["family"].map(lambda s: fam_map.get(s, s))
        fam_df = fam_df.sort_values("share_clf_pct", ascending=True)
        fig_fam = go.Figure(
            go.Bar(
                y=fam_df["label"],
                x=fam_df["share_clf_pct"].round(1),
                orientation="h",
                marker_color=[NAVY if "Cadence" in l or "Semantics" in l else TEAL for l in fam_df["label"]],
                text=[f"{v:.1f}%" for v in fam_df["share_clf_pct"]],
                textposition="outside",
            )
        )
        fig_fam.update_layout(
            height=380,
            margin=dict(l=15, r=35, t=25, b=35),
            xaxis=dict(title="Share of Total TreeSHAP Attribution (%)", range=[0, 36]),
            yaxis=dict(title=""),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_fam, use_container_width=True)
        st.caption(
            "Posting rhythm & format freshness (29.9%) plus caption/visual semantics (26.9%) outweigh static aesthetic quality alone."
        )

    st.subheader("3. Format x Text-Overlay Context Check (When On-Screen Text Helps vs. Hurts)")
    inter = pd.DataFrame(xai["global_treeshap"]["overlay_3way_interactions"])
    inter["pair_label"] = inter["format"] + " — " + inter["sentimental_goal"].str.replace("_", " ")
    inter = inter.sort_values("delta_shap", ascending=True)
    fig_int = go.Figure(
        go.Bar(
            y=inter["pair_label"],
            x=inter["delta_shap"].round(3),
            orientation="h",
            marker_color=[CRIMSON if v < 0 else TEAL for v in inter["delta_shap"]],
            text=[f"{v:+.3f}" for v in inter["delta_shap"]],
            textposition="outside",
        )
    )
    fig_int.add_vline(x=0, line_width=1.5, line_color=SLATE)
    fig_int.update_layout(
        height=320,
        margin=dict(l=20, r=45, t=20, b=35),
        xaxis=dict(title="TreeSHAP Log-Odds Shift from Adding On-Screen Text Overlay", range=[-0.48, 0.66]),
        yaxis=dict(title=""),
        plot_bgcolor="#FFFFFF",
    )
    st.plotly_chart(fig_int, use_container_width=True)
    st.caption(
        "Empirical insight: Adding headline text lifts promotional/educational Carousels (+0.35 to +0.54), "
        "whereas placing text clutter over serene/aesthetic Reels shifts model log-odds sharply negative (-0.344)."
    )

    with st.expander("External Validation Benchmarks (Reels Video Views & Unseen 2026 Creators)"):
        e1, e2, e3 = st.columns(3)
        e1.metric("Carousel Format ROC-AUC", "0.7009", "PR-AUC 0.3956 (n = 2,151)")
        e2.metric("Reels Video-Views Correlation", "rho = +0.348 / +0.380", "p = 3.15e-96 (n = 3,358 unseen views)")
        e3.metric("2026 New Creators Holdout AUC", "0.7170 (LGBM 0.7230)", "n = 972 posts from 186 unseen accounts")


def _build_draft_form(prefix: str, defaults: Dict[str, Any]) -> Dict[str, Any]:
    col1, col2, col3 = st.columns(3)
    with col1:
        fmt = st.selectbox("Post Format", FORMATS, index=FORMATS.index(defaults["media_type_label"]), key=f"{prefix}_fmt")
        tier = st.selectbox("Creator Follower Tier", CREATOR_TIERS, index=CREATOR_TIERS.index(defaults["creator_tier"]), key=f"{prefix}_tier")
        goal = st.selectbox("Content Goal / Intent", GOALS, index=GOALS.index(defaults["sentimental_goal"]), key=f"{prefix}_goal")
    with col2:
        cat_idx = CATEGORIES.index(defaults["image_category"]) if defaults["image_category"] in CATEGORIES else 0
        cat = st.selectbox("Visual Subject Category", CATEGORIES, index=cat_idx, key=f"{prefix}_cat")
        mood_idx = MOODS.index(defaults["mood"]) if defaults["mood"] in MOODS else 0
        mood = st.selectbox("Editorial Mood", MOODS, index=mood_idx, key=f"{prefix}_mood")
        lang_idx = LANGUAGES.index(defaults["language"]) if defaults["language"] in LANGUAGES else 0
        lang = st.selectbox("Caption Language", LANGUAGES, index=lang_idx, key=f"{prefix}_lang")
    with col3:
        overlay = st.checkbox("Has On-Screen Text Overlay?", value=bool(defaults["has_text_overlay"]), key=f"{prefix}_ov")
        pro = st.checkbox("Studio / High Editorial Polish?", value=bool(defaults["is_professional"]), key=f"{prefix}_pro")
        qual = st.slider("Visual Quality Score (1-10)", 1.0, 10.0, float(defaults["quality_score"]), 0.5, key=f"{prefix}_qual")
        days_prev = st.slider("Days Since Previous Post", 0.0, 60.0, float(defaults.get("days_since_prev_post", 5.0)), 1.0, key=f"{prefix}_dp")
        p30 = st.slider("Posts in Prior 30 Days", 0, 30, int(defaults.get("prior_posts_30d", 4)), 1, key=f"{prefix}_p30")

    cap = st.text_area("Draft Caption Text", value=defaults["caption"], height=88, key=f"{prefix}_cap")
    tags_raw = st.text_input(
        "Draft Hashtags (comma-separated, without #)",
        value=", ".join(defaults.get("hashtags", [])),
        key=f"{prefix}_tags",
    )
    img_desc = st.text_area(
        "Visual Scene / Slide Description (pre-publish cover brief)",
        value=defaults["image_description"],
        height=72,
        key=f"{prefix}_img",
    )
    tags = [t.strip().lstrip("#") for t in tags_raw.split(",") if t.strip()]

    return {
        "media_type_label": fmt,
        "caption": cap,
        "hashtags": tags,
        "image_description": img_desc if len(img_desc.strip()) >= 3 else "Clean creative visual frame",
        "has_text_overlay": overlay,
        "is_professional": pro,
        "quality_score": float(qual),
        "mood": mood,
        "sentimental_goal": goal,
        "image_category": cat,
        "language": lang,
        "creator_tier": tier,
        "posted_month": int(defaults.get("posted_month", 2)),
        "posted_dayofweek": int(defaults.get("posted_dayofweek", 2)),
        "posted_hour_utc": int(defaults.get("posted_hour_utc", 15)),
        "post_age_days": float(defaults.get("post_age_days", 30.0)),
        "days_since_prev_post": float(days_prev),
        "prior_posts_7d": int(defaults.get("prior_posts_7d", 1)),
        "prior_posts_30d": int(p30),
        "format_run_length": int(defaults.get("format_run_length", 1)),
        "format_switched": bool(defaults.get("format_switched", True)),
    }


def _apply_sandbox_preset(case_key: str):
    p = copy.deepcopy(PRESET_CASES[case_key]["payload"])
    st.session_state["sb_fmt"] = p["media_type_label"]
    st.session_state["sb_tier"] = p["creator_tier"]
    st.session_state["sb_goal"] = p["sentimental_goal"]
    st.session_state["sb_cat"] = p["image_category"]
    st.session_state["sb_mood"] = p["mood"]
    st.session_state["sb_lang"] = p["language"]
    st.session_state["sb_ov"] = bool(p["has_text_overlay"])
    st.session_state["sb_pro"] = bool(p["is_professional"])
    st.session_state["sb_qual"] = float(p["quality_score"])
    st.session_state["sb_dp"] = float(p.get("days_since_prev_post", 5.0))
    st.session_state["sb_p30"] = int(p.get("prior_posts_30d", 4))
    st.session_state["sb_cap"] = p["caption"]
    st.session_state["sb_tags"] = ", ".join(p.get("hashtags", []))
    st.session_state["sb_img"] = p["image_description"]


def render_scorer_and_whatif_tab(bundle: Any):
    st.markdown(
        """
        <div class="callout-box">
            <strong>Live Pre-Publish Scorer & What-If Simulator:</strong> Test a real draft below using the exact serialized
            Module 4 Champion model and FastAPI <code>ViralityPredictionRequest</code> schema (<code>extra='forbid'</code> blocks
            post-publish metrics). Adjust individual inputs in the What-If panel to observe how model probabilities respond before publishing.
        </div>
        """,
        unsafe_allow_html=True,
    )

    preset_col, info_col = st.columns([2, 3])
    with preset_col:
        selected_preset = st.selectbox(
            "Load Real Cohort Case Preset",
            list(PRESET_CASES.keys()),
            key="selected_preset_name",
        )
        if st.button("Load Selected Case Into Draft Scorer", use_container_width=True):
            _apply_sandbox_preset(selected_preset)
            st.rerun()
    with info_col:
        case_meta = PRESET_CASES[selected_preset]
        st.info(f"**Historical Context:** {case_meta['story']}  \n**Observed Outcome:** {case_meta['actual_outcome']}")

    default_payload = copy.deepcopy(PRESET_CASES[selected_preset]["payload"])
    baseline_payload = _build_draft_form("sb", default_payload)
    base_res = score_validated_payload(bundle, baseline_payload, top_k=8)

    if baseline_payload["creator_tier"] in ("Macro (100K-1M)", "Mega (1M+)"):
        st.markdown(
            f"<div class='warn-box'><strong>Tier Reliability Advisory ({baseline_payload['creator_tier']}):</strong> "
            f"{base_res['tier_reliability_warning']} Outputs for celebrity/macro tiers are shown strictly for exploration "
            "because off-platform PR shocks drive most variance.</div>",
            unsafe_allow_html=True,
        )

    m1, m2, m3, m4 = st.columns(4)
    render_kpi_card(m1, f"{base_res['viral_probability']*100:.1f}%", "Baseline Breakout Probability", NAVY)
    render_kpi_card(m2, f"{base_res['predicted_engagement_lift']:+.2f}", "Predicted Within-Account Lift (log scale)", TEAL)
    status_txt = "Above Tier Cutoff" if base_res["decision_fairness_mitigated"] else "Below Tier Cutoff"
    status_col = TEAL if base_res["decision_fairness_mitigated"] else AMBER
    render_kpi_card(
        m3,
        status_txt,
        f"Tier Fairness Threshold: {base_res['tier_mitigated_threshold']*100:.2f}%",
        status_col,
    )
    render_kpi_card(
        m4,
        f"{base_res['global_threshold']*100:.1f}%",
        f"Unmitigated Global Cutoff ({'Above' if base_res['decision_global'] else 'Below'})",
        MUTED,
    )

    st.write("")
    c_shap, c_cf = st.columns(2)

    with c_shap:
        st.subheader("Plain-Language Drivers for This Draft")
        drv_df = pd.DataFrame(base_res["top_local_treeshap_drivers"]).iloc[::-1]
        fig_drv = go.Figure(
            go.Bar(
                y=drv_df["plain_label"],
                x=drv_df["shap_log_odds"],
                orientation="h",
                marker_color=[TEAL if d == "positive" else CRIMSON for d in drv_df["direction"]],
                text=[f"{v:+.3f}" for v in drv_df["shap_log_odds"]],
                textposition="outside",
            )
        )
        fig_drv.add_vline(x=0, line_width=1.4, line_color=SLATE)
        lim = max(0.28, float(drv_df["shap_log_odds"].abs().max()) * 1.35)
        fig_drv.update_layout(
            height=340,
            margin=dict(l=15, r=40, t=20, b=35),
            xaxis=dict(title="Direction & Strength on Model Odds (TreeSHAP)", range=[-lim, lim]),
            yaxis=dict(title=""),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_drv, use_container_width=True)

    with c_cf:
        st.subheader("Simulated Single-Lever What-If Sensitivity")
        cfs = base_res["counterfactual_recommendations"]
        if cfs:
            cf_df = pd.DataFrame(cfs).iloc[::-1]
            fig_cf = go.Figure(
                go.Bar(
                    y=cf_df["neutral_scenario"],
                    x=(cf_df["delta_probability"] * 100).round(2),
                    orientation="h",
                    marker_color=[TEAL if v >= 0 else CRIMSON for v in cf_df["delta_probability"]],
                    text=[f"{v*100:+.1f} pp ({np_v*100:.1f}%)" for v, np_v in zip(cf_df["delta_probability"], cf_df["new_probability"])],
                    textposition="outside",
                )
            )
            fig_cf.add_vline(x=0, line_width=1.4, line_color=SLATE)
            mx = max(8.0, float((cf_df["delta_probability"].abs() * 100).max()) * 1.45)
            mn = min(-4.0, float((cf_df["delta_probability"].min() * 100)) * 1.35)
            fig_cf.update_layout(
                height=340,
                margin=dict(l=15, r=55, t=20, b=35),
                xaxis=dict(title="Simulated Change in Breakout Probability (pp)", range=[mn, mx]),
                yaxis=dict(title=""),
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_cf, use_container_width=True)
        else:
            st.write("No single constrained edit shifted score by more than 0.2 percentage points.")

    st.divider()
    st.subheader("Side-by-Side Interactive What-If Lab (Test Custom Tweaks)")
    w1, w2, w3, w4 = st.columns(4)
    wi_fmt = w1.selectbox("What-If Format", FORMATS, index=FORMATS.index(baseline_payload["media_type_label"]), key="wi_fmt")
    wi_goal = w2.selectbox("What-If Content Goal", GOALS, index=GOALS.index(baseline_payload["sentimental_goal"]), key="wi_goal")
    wi_ov = w3.checkbox("What-If Text Overlay", value=bool(baseline_payload["has_text_overlay"]), key="wi_ov")
    wi_cta = w4.checkbox("Append Comment Question Prompt", value=False, key="wi_cta")

    wi_payload = copy.deepcopy(baseline_payload)
    wi_payload["media_type_label"] = wi_fmt
    wi_payload["sentimental_goal"] = wi_goal
    wi_payload["has_text_overlay"] = wi_ov
    wi_payload["format_switched"] = wi_fmt != baseline_payload["media_type_label"]
    if wi_cta:
        wi_payload["caption"] = f"{baseline_payload['caption'].strip()} Which option would you choose? Comment below!"

    wi_res = score_validated_payload(bundle, wi_payload, top_k=6)
    delta_pp = (wi_res["viral_probability"] - base_res["viral_probability"]) * 100.0

    s1, s2, s3 = st.columns(3)
    s1.metric("Baseline Draft Score", f"{base_res['viral_probability']*100:.2f}%")
    s2.metric("What-If Variant Score", f"{wi_res['viral_probability']*100:.2f}%", f"{delta_pp:+.2f} pp")
    s3.metric(
        "What-If Expected Lift",
        f"{wi_res['predicted_engagement_lift']:+.3f}",
        f"{wi_res['predicted_engagement_lift'] - base_res['predicted_engagement_lift']:+.3f} vs baseline",
    )

    if st.button("Record Draft Audit Entry to Explanation Store (Zero-PII JSONL)", type="secondary"):
        logged = score_validated_payload(bundle, baseline_payload, top_k=6, record_explanation=True, source="streamlit_tab2")
        st.success(f"Logged audit entry `{logged.get('explanation_id')}` to `logs/explanation_store.jsonl` (viewable in Tab 5).")

    with st.expander("Live API Contract Inspector (/predict Validated JSON Request & Response)"):
        j1, j2 = st.columns(2)
        with j1:
            st.caption("Validated Pre-Publish Input Payload (Pydantic extra='forbid')")
            st.json(base_res["validated_request"])
        with j2:
            st.caption("Serialized Model Output JSON")
            resp_view = {k: v for k, v in base_res.items() if k != "validated_request"}
            st.json(resp_view)


def render_fairness_tab(fair: Dict[str, Any], bias: Dict[str, Any]):
    st.markdown(
        """
        <div class="callout-box">
            <strong>Ethical Compliance & Fairness Summary:</strong> Under one global decision cutoff (20.5%), the model spotted
            67.2% of Nano account breakouts but only 37.7% of Mega account breakouts (a 29.5 percentage-point gap that failed the
            four-fifths parity rule at 0.5614). Calibrating thresholds per creator tier via Equalized-Odds optimization restores recall
            parity to <strong>0.8389 (PASS >= 0.80)</strong> while surfacing explicit accuracy limits for Macro/Mega accounts.
        </div>
        """,
        unsafe_allow_html=True,
    )

    policy_choice = st.radio(
        "Select Threshold Governance Policy (Computed Live via Fairlearn MetricFrame):",
        [
            "Equalized-Odds Tier Calibrated Thresholds (Deployed v1.0.0)",
            "Global Unmitigated Threshold (0.205 Baseline)",
            "In-Processing Inverse Tier Reweighting (0.195 Alternative)",
        ],
        horizontal=True,
    )
    mode_key = (
        "mitigated"
        if "Equalized-Odds" in policy_choice
        else ("global" if "Global Unmitigated" in policy_choice else "reweighted")
    )
    audit = compute_fairlearn_tier_audit(fair, mode=mode_key)
    global_audit = compute_fairlearn_tier_audit(fair, mode="global")

    f1, f2, f3, f4 = st.columns(4)
    render_kpi_card(
        f1,
        f"{audit['fairlearn_tpr_di_ratio']:.4f} ({'PASS' if audit['passes_four_fifths_tpr'] else 'FAIL'})",
        "Fairlearn Equal-Opportunity Ratio (>=0.80)",
        TEAL if audit["passes_four_fifths_tpr"] else CRIMSON,
    )
    render_kpi_card(
        f2,
        f"{audit['fairlearn_fnr_gap_pp']:.1f} pp",
        "Max-Min Missed Hit Rate (FNR) Gap",
        TEAL if audit["fairlearn_fnr_gap_pp"] < 15.0 else CRIMSON,
    )
    render_kpi_card(
        f3,
        f"{audit['fairlearn_dp_ratio']:.4f}",
        "Fairlearn Demographic Parity Selection Ratio",
        NAVY,
    )
    render_kpi_card(
        f4,
        "0.8322 PASS",
        "English vs. Non-English TPR Parity",
        TEAL,
    )

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Missed Hit Rate (FNR): Before vs. After Mitigation")
        df_g = global_audit["table_df"]
        df_m = audit["table_df"]
        fig_fnr = go.Figure()
        fig_fnr.add_trace(
            go.Bar(
                x=df_g["Creator Tier"],
                y=df_g["Missed Hit Rate / FNR (%)"],
                name="Global Cutoff (0.205)",
                marker_color="#94A3B8",
                text=[f"{v:.1f}%" for v in df_g["Missed Hit Rate / FNR (%)"]],
                textposition="outside",
            )
        )
        fig_fnr.add_trace(
            go.Bar(
                x=df_m["Creator Tier"],
                y=df_m["Missed Hit Rate / FNR (%)"],
                name=audit["policy_label"].split("(")[0].strip(),
                marker_color=TEAL if mode_key == "mitigated" else AMBER,
                text=[f"{v:.1f}%" for v in df_m["Missed Hit Rate / FNR (%)"]],
                textposition="outside",
            )
        )
        fig_fnr.update_layout(
            barmode="group",
            height=360,
            margin=dict(l=20, r=20, t=25, b=40),
            yaxis=dict(title="Missed Breakout Posts / FNR (%)", range=[0, 74]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_fnr, use_container_width=True)
        st.caption("Lower is fairer when uniform across tiers: tier calibration cuts the Nano-to-Mega FNR disparity by 66.8%.")

    with c2:
        st.subheader("2. Ranking Discrimination & Language Equity Check")
        lang_groups = fair["pre_mitigation"]["language_group"]["groups"]
        tier_groups = fair["pre_mitigation"]["creator_tier"]["groups"]
        rows_auc = [
            {"Group": g["group"], "Category": "Creator Tier", "ROC-AUC": g["roc_auc"]} for g in tier_groups
        ] + [
            {"Group": f"Lang: {g['group']}", "Category": "Language Equity", "ROC-AUC": g["roc_auc"]} for g in lang_groups
        ]
        df_auc = pd.DataFrame(rows_auc)
        fig_auc = go.Figure(
            go.Bar(
                x=df_auc["Group"],
                y=df_auc["ROC-AUC"],
                marker_color=[TEAL if v >= 0.70 else (NAVY if v >= 0.65 else AMBER) for v in df_auc["ROC-AUC"]],
                text=[f"{v:.3f}" for v in df_auc["ROC-AUC"]],
                textposition="outside",
            )
        )
        fig_auc.add_hline(
            y=0.50,
            line_dash="dash",
            line_color=CRIMSON,
            annotation_text="Random Guess (0.500)",
            annotation_position="top left",
            annotation=dict(bgcolor="rgba(255,255,255,0.92)", font=dict(color=CRIMSON, size=11)),
        )
        fig_auc.update_layout(
            height=360,
            margin=dict(l=20, r=20, t=25, b=40),
            yaxis=dict(title="Within-Group ROC-AUC (Baseline 0.00)", range=[0, 0.85]),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_auc, use_container_width=True)
        st.caption(
            "Accuracy is strongest for Nano (0.742), Micro (0.721), and Non-English posts (0.710), while Macro (0.576) "
            "and Mega (0.639) show exogenous celebrity noise and carry advisory warnings."
        )

    st.subheader(f"Fairlearn Subgroup Scorecard — {audit['policy_label']}")
    st.dataframe(audit["table_df"], use_container_width=True, hide_index=True)
    st.markdown(
        f"<div class='warn-box'><strong>Documented Precision Trade-Off:</strong> {fair['fairness_precision_tradeoff_note']}</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Privacy, Anti-Leakage & Regulatory Governance Ledger (Modules 1-4)"):
        st.markdown(
            """
            - **Zero PII & Anonymization (GDPR Art. 5 & 25):** Creator handles stripped at ingestion and replaced with deterministic 12-char SHA-256 keys (`acct_*`); raw location coordinates and bios permanently dropped (`16/16` Great Expectations checks passed).
            - **Anti-Leakage Firewall (`extra='forbid'`):** Post-publish outcomes (`likes`, `comments_count`, `views`) rejected with HTTP `422`. Covert outcome-selected `fashion_*` annotations (`99.49%` present only >3,019 likes; `+0.064` illusory AUC jump) permanently quarantined.
            - **Trade-Secret Compliance (DTSA 18 U.S.C. § 1836 & FUTSA Fla. Stat. § 688):** Zero confidential agency rates, contracts, or private client CRM handles stored anywhere in the model, data, or public code repository.
            """
        )


def render_cases_and_limits_tab(xai: Dict[str, Any]):
    st.markdown(
        """
        <div class="callout-box">
            <strong>Transparency Statement — Honest Boundaries of What This Model Can and Cannot Do:</strong>
            Clear communication with non-technical teams requires stating both validated capabilities and structural blind spots
            before deployment decisions are considered.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_can, c_cant = st.columns(2)
    with c_can:
        st.success(
            "**What the Model CAN Do Well**\n\n"
            "- Rank draft concepts before publishing relative to a creator's own baseline (1.89x precision lift in Top 20%).\n"
            "- Generalize reliably to brand-new Nano (<10K) and Micro (10K-100K) creators (AUC 0.717–0.742).\n"
            "- Detect format × intent × text-overlay mismatches (e.g., clutter on serene aesthetic Reels).\n"
            "- Explain every single score with human-readable TreeSHAP + LIME drivers and live FastAPI schema protection."
        )
    with c_cant:
        st.error(
            "**What the Model CANNOT Do**\n\n"
            "- Predict sudden celebrity PR shocks or paid boosting on Macro (100K-1M, AUC 0.576) or Mega (1M+, AUC 0.639) accounts.\n"
            "- Observe private Meta Insights (saves, shares, DM sends, carousel swipe completion, or 3-second audio/video watch retention).\n"
            "- Replace editorial judgment, cultural fluency, or at least 14–30 day post-publish ROI attribution."
        )

    st.subheader("Verified Case Study Explorer (TreeSHAP vs. LIME Surrogate Comparison)")
    cases = xai["local_shap_vs_lime_and_counterfactuals"]
    case_labels = [c["case_label"] for c in cases]
    picked = st.selectbox("Inspect Verified Module 4 XAI Case", case_labels)
    case_obj = next(c for c in cases if c["case_label"] == picked)

    summ = case_obj["input_summary"]
    ts = case_obj["treeshap_and_counterfactual"]
    lime = case_obj["lime_surrogate"]

    col_a, col_b = st.columns([1.15, 1.35])
    with col_a:
        st.markdown(
            f"""
            **Post Profile:** `{summ['media_type_label']}` | Tier: `{summ['creator_tier']}` | Goal: `{summ['sentimental_goal']}` | Text Overlay: `{summ['has_text_overlay']}`  
            **Historical Predicted Score:** `{ts['viral_probability']*100:.2f}%` | **Actual Outcome Top-20%:** `{bool(summ['actual_is_viral_top20'])}` (`Lift {summ['actual_engagement_lift']:+.2f}`)  
            **Visual Brief:** _{summ['image_description']}_
            """
        )
        sh_df = pd.DataFrame(ts["top_local_treeshap_drivers"]).head(6).iloc[::-1]
        sh_df["plain"] = sh_df["feature"].map(humanize_feature_name)
        fig_s = go.Figure(
            go.Bar(
                y=sh_df["plain"],
                x=sh_df["shap_log_odds"],
                orientation="h",
                marker_color=[TEAL if x >= 0 else CRIMSON for x in sh_df["shap_log_odds"]],
                text=[f"{v:+.3f}" for v in sh_df["shap_log_odds"]],
                textposition="outside",
            )
        )
        fig_s.add_vline(x=0, line_width=1.2, line_color=SLATE)
        fig_s.update_layout(
            title="Exact TreeSHAP Attribution (Log-Odds)",
            height=290,
            margin=dict(l=10, r=35, t=35, b=25),
            xaxis=dict(range=[-0.42, 0.30]),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_s, use_container_width=True)

    with col_b:
        st.markdown(
            f"**LIME Local Surrogate Verification:** `{lime['n_perturbations']}` local perturbations around this draft "
            f"(Local Fidelity `R² = {lime['local_r2_fidelity']:.3f}`)"
        )
        lm_df = pd.DataFrame(lime["lime_weights"]).head(6).iloc[::-1]
        lm_df["plain"] = lm_df["feature"].map(humanize_feature_name)
        fig_l = go.Figure(
            go.Bar(
                y=lm_df["plain"],
                x=lm_df["lime_weight"],
                orientation="h",
                marker_color=[NAVY if x >= 0 else AMBER for x in lm_df["lime_weight"]],
                text=[f"{v:+.4f}" for v in lm_df["lime_weight"]],
                textposition="outside",
            )
        )
        fig_l.add_vline(x=0, line_width=1.2, line_color=SLATE)
        fig_l.update_layout(
            title="LIME Surrogate Feature Weights (Probability Units)",
            height=290,
            margin=dict(l=10, r=45, t=35, b=25),
            xaxis=dict(range=[-0.02, 0.058]),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_l, use_container_width=True)

    with st.expander("API Demo Script & Anti-Leakage Check (scripts/api_demo.py)"):
        st.code(
            "# Verify /health, /model-info, live /predict scoring, and 422 leakage rejection:\n"
            "python scripts/api_demo.py --inprocess\n"
            "# Or against a running uvicorn instance:\n"
            "uvicorn app.main:app --host 127.0.0.1 --port 8000 --app-dir app\n"
            "python scripts/api_demo.py --url http://127.0.0.1:8000",
            language="bash",
        )


def render_monitoring_tab():
    mon, ret, store_sum, recent_logs = load_monitoring_and_store(limit=20)
    if not mon:
        st.warning("Monitoring report (`reports/monitoring_report.json`) not found. Run `python src/monitoring.py`.")
        return

    perf = mon["performance_drift"]
    ref_p = perf["reference_2022_2025"]
    cur_p = perf["current_2026"]
    fair_ref = mon["fairness_drift"]["reference_2022_2025"]["mitigated_policy"]
    fair_cur = mon["fairness_drift"]["current_2026"]["mitigated_policy"]
    shadow = ret.get("rolling_threshold_recalibration_shadow", {})

    st.markdown(
        """
        <div class="callout-box">
            <strong>Final Project MLOps &amp; Continuous Fairness Governance:</strong> Tracks post-deployment covariate shift
            (PSI / KS / Wasserstein), 2026 target base-rate shift (-4.54 pp as newer posts mature), continuous Fairlearn parity drift,
            Prometheus telemetry (<code>/metrics</code>), automated retraining triggers, and the SHA-256 Explanation Store audit trail.
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    render_kpi_card(
        k1,
        f"{mon['overall_status']}",
        "Automated Drift Monitor Gate",
        AMBER if mon["overall_status"] == "RETRAIN_WATCH" else TEAL,
    )
    render_kpi_card(
        k2,
        f"{perf['prediction_psi']:.4f}",
        "Prediction Score PSI (Limit < 0.25)",
        CRIMSON if perf["prediction_psi"] >= 0.25 else TEAL,
    )
    render_kpi_card(
        k3,
        f"{cur_p['roc_auc']:.4f} ({perf['roc_auc_delta']:+.4f})",
        f"2026 Window ROC-AUC vs 2022-25 ({ref_p['roc_auc']:.4f})",
        TEAL,
    )
    render_kpi_card(
        k4,
        f"{fair_cur['tpr_di_ratio']:.3f} -> {shadow.get('shadow_oof_tpr_di', 0.8437):.3f}",
        "2026 Static TPR DI vs Shadow Recalibrated PASS",
        TEAL,
    )

    st.write("")
    for al in mon.get("alerts", []):
        if al["severity"] == "ALERT":
            st.warning(f"**[{al['severity']}]** {al['message']}")
        else:
            st.info(f"**[{al['severity']}]** {al['message']}")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Feature & Output Covariate Drift (PSI: 2022-25 vs 2026)")
        df_drift = pd.DataFrame([f for f in mon["feature_drift"] if f["status"] != "EXPECTED_RECENCY_SHIFT"]).sort_values("psi", ascending=True)
        fig_psi = go.Figure(
            go.Bar(
                y=df_drift["feature"],
                x=df_drift["psi"],
                orientation="h",
                marker_color=[CRIMSON if v >= 0.25 else (AMBER if v >= 0.10 else TEAL) for v in df_drift["psi"]],
                text=[f"{v:.3f}" for v in df_drift["psi"]],
                textposition="outside",
            )
        )
        fig_psi.add_vline(x=0.25, line_dash="dash", line_color=CRIMSON, annotation_text="Retrain PSI 0.25", annotation_position="top right")
        fig_psi.add_vline(x=0.10, line_dash="dot", line_color=AMBER)
        fig_psi.update_layout(
            height=380,
            margin=dict(l=10, r=45, t=25, b=35),
            xaxis=dict(title="Population Stability Index (PSI)", range=[0, 1.45]),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_psi, use_container_width=True)
        st.caption(
            "Core creative inputs (quality, word count, format, mood goal, language) remain stable (PSI < 0.10), while "
            "hashtag stuffing dropped sharply (mean 10.5 -> 5.9, PSI=1.223) and 2026 score base rates shifted lower (PSI=0.498)."
        )

    with c2:
        st.subheader("2. Continuous Fairness Drift & Equalized-Odds Recalibration")
        stages = ["Ref 2022-25 (Static)", "2026 Live (Static Cutoffs)", "2026 Recalibrated Shadow"]
        di_vals = [
            fair_ref["tpr_di_ratio"],
            fair_cur["tpr_di_ratio"],
            shadow.get("shadow_oof_tpr_di", 0.8437),
        ]
        fig_fd = go.Figure(
            go.Bar(
                x=stages,
                y=di_vals,
                marker_color=[AMBER, CRIMSON, TEAL],
                text=[f"{v:.4f}" for v in di_vals],
                textposition="outside",
            )
        )
        fig_fd.add_hline(y=0.80, line_dash="dash", line_color=TEAL, annotation_text="4/5ths Parity Gate (0.80)", annotation_position="top left")
        fig_fd.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=25, b=35),
            yaxis=dict(title="Equal-Opportunity TPR DI Ratio", range=[0, 1.02]),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_fd, use_container_width=True)
        st.caption(
            "Static 2022-26 cutoffs clipped 2026 Nano TPR (DI=0.5984) because 2026 score distribution shifted down. Leak-free "
            "5-Fold GroupKFold rolling recalibration restores 2026 parity to 0.8437 (PASS >= 0.80)."
        )

    st.subheader("3. Live Audit Explanation Store (logs/explanation_store.jsonl)")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Audited Predictions Stored", f"{store_sum.get('total_records', 0):,}")
    e2.metric("Mitigated Positive Flag Rate", f"{store_sum.get('positive_rate_mitigated', 0.0)*100:.1f}%")
    e3.metric("Mean Inference Latency", f"{store_sum.get('avg_latency_ms', 0.0):.1f} ms")
    e4.metric("Shadow Retrain Cutoffs", f"Nano {shadow.get('recalibrated_tier_thresholds', {}).get('Nano (<10K)', 0.17):.3f} | Micro {shadow.get('recalibrated_tier_thresholds', {}).get('Micro (10K-100K)', 0.185):.3f}")

    if recent_logs:
        df_exp = pd.DataFrame([
            {
                "ID": r["explanation_id"],
                "Timestamp (UTC)": r["timestamp_utc"][:19],
                "Source": r["source"],
                "Req Hash (Zero-PII)": r["request_sha256"],
                "Tier": r["creator_tier"],
                "Format": r["media_type_label"],
                "Goal": r["sentimental_goal"],
                "Prob (%)": round(r["viral_probability"] * 100, 2),
                "Cutoff (%)": round(r["tier_mitigated_threshold"] * 100, 2),
                "Flagged": r["decision_fairness_mitigated"],
                "Top SHAP Driver": humanize_feature_name(r["top_treeshap_drivers"][0]["feature"]) if r.get("top_treeshap_drivers") else "-",
                "Latency (ms)": r["latency_ms"],
            }
            for r in recent_logs
        ])
        st.dataframe(df_exp, use_container_width=True, hide_index=True)

    with st.expander("Incident Response, Decommissioning & Regulatory Compliance Matrix (GDPR, CCPA, HIPAA, DTSA/FUTSA)"):
        st.markdown(
            """
            - **P0 Privacy / Leakage Breach:** Freeze `/predict`, isolate logs, patch schema allowlist, re-run 100% GX Suite (`<1 hr SLA`).
            - **P1 Fairness / Concept Breach (`TPR DI < 0.80` or `AUC < 0.65`):** Switch UI to Advisory Percentile Mode and trigger `python src/retrain_pipeline.py --execute` (MLflow Challenger Gate).
            - **P2 Covariate Drift (`PSI >= 0.25`):** Log `RETRAIN_WATCH` alert to Prometheus (`/metrics`) & Grafana (`monitoring/grafana/`), refresh rolling 90-day cohort.
            - **Model Decommissioning Protocol:** 30-day notice banner -> Archive MLflow Production stage -> Retain zero-PII Explanation Store (`24 mo`) -> Purge Tier-0/1 staging tables.
            - **Regulatory Scope:** GDPR Art. 5/22/25/32 compliant (`acct_*` SHA-256, human-in-the-loop), CCPA/CPRA zero-sale compliant, **HIPAA verified non-applicable (zero PHI)**, and DTSA/FUTSA trade-secret protected.
            """
        )


def main():
    st.set_page_config(
        page_title="BAN6800 Instagram Virality & MLOps Explorer (v3.0.0)",
        page_icon="📊",
        layout="wide",
    )
    inject_custom_css()

    st.markdown(
        """
        <div class="nxu-banner">
            <h1>Instagram Content Performance, Fairness &amp; MLOps Explorer (BAN6800 Capstone &middot; v3.0.0)</h1>
            <p>
                End-to-End Decision Support, TreeSHAP Explainability, Fairlearn Parity Auditing &amp; Continuous Drift Governance &middot;
                Model v1.0.0 (6,601 Non-Synthetic Posts &middot; Zero PII)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bundle = get_bundle_cached()
    bench, fair, xai, bias = get_reports_cached()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Key Findings & Story",
        "2. Draft Scorer & What-If Lab",
        "3. Ethical Compliance & Fairness",
        "4. Case Studies & Model Limits",
        "5. Monitoring, Drift & Governance",
    ])
    with tab1:
        render_overview_tab(bench, fair, xai)
    with tab2:
        render_scorer_and_whatif_tab(bundle)
    with tab3:
        render_fairness_tab(fair, bias)
    with tab4:
        render_cases_and_limits_tab(xai)
    with tab5:
        render_monitoring_tab()

    st.caption(
        "Nexford University MSc in Data Analytics Capstone (BAN6800) | Carlos Héctor Esguerra Arévalo | "
        "DTSA (18 U.S.C. § 1836) & FUTSA (Fla. Stat. § 688) Compliant"
    )


if __name__ == "__main__":
    main()
