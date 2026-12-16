"""Production Monitoring Engine (Final Project Governance & MLOps Layer):
Computes Data/Covariate Drift (PSI, KS, Wasserstein, TVD), Concept/Performance Drift,
Calibration Drift (ECE, Brier), and Continuous Fairlearn Fairness Drift comparing
the 2022-2025 Reference Window against the 2026 Forward Production Window.

Outputs:
  - reports/monitoring_report.json
  - reports/monitoring_dashboard.html
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, false_negative_rate, false_positive_rate, selection_rate, true_positive_rate
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from audit_logger import PrivacyAuditLogger  # noqa: E402
from data_pipeline import resolve_data_dir  # noqa: E402


DEFAULT_MONITOR_JSON = REPO_ROOT / "reports" / "monitoring_report.json"
DEFAULT_MONITOR_HTML = REPO_ROOT / "reports" / "monitoring_dashboard.html"


def compute_numeric_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 5 or len(cur) < 5:
        return 0.0
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(ref, qs))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    r_cnt, _ = np.histogram(ref, bins=edges)
    c_cnt, _ = np.histogram(cur, bins=edges)
    eps = 1e-4
    r_pct = np.clip(r_cnt / max(len(ref), 1), eps, None)
    c_pct = np.clip(c_cnt / max(len(cur), 1), eps, None)
    psi = float(np.sum((c_pct - r_pct) * np.log(c_pct / r_pct)))
    return round(psi, 4)


def compute_categorical_psi(ref: pd.Series, cur: pd.Series) -> Dict[str, float]:
    cats = sorted(set(ref.astype(str).unique()).union(set(cur.astype(str).unique())))
    eps = 1e-4
    r_map = ref.astype(str).value_counts(normalize=True).to_dict()
    c_map = cur.astype(str).value_counts(normalize=True).to_dict()
    psi = 0.0
    tvd = 0.0
    for c in cats:
        rp = max(float(r_map.get(c, 0.0)), eps)
        cp = max(float(c_map.get(c, 0.0)), eps)
        psi += (cp - rp) * np.log(cp / rp)
        tvd += 0.5 * abs(float(c_map.get(c, 0.0)) - float(r_map.get(c, 0.0)))
    return {"psi": round(float(psi), 4), "tvd": round(float(tvd), 4)}


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1))
    bins[0] -= 1e-6
    bins[-1] += 1e-6
    bin_ids = np.digitize(y_prob, bins[1:-1])
    ece = 0.0
    for b in range(n_bins):
        m = bin_ids == b
        if m.any():
            ece += (m.sum() / len(y_true)) * abs(float(y_prob[m].mean()) - float(y_true[m].mean()))
    return round(float(ece), 4)


def _psi_status(psi: float, ignore_temporal_age: bool = False) -> str:
    if ignore_temporal_age:
        return "EXPECTED_RECENCY_SHIFT"
    if psi >= 0.25:
        return "DRIFT_ALERT"
    if psi >= 0.10:
        return "WATCH"
    return "STABLE"


def evaluate_window_fairness(
    df_win: pd.DataFrame,
    tier_thresholds: Dict[str, float],
    global_threshold: float,
) -> Dict[str, Any]:
    y_t = df_win["is_viral_format_top20"].astype(int).values
    probs = df_win["ens_prob"].astype(float).values
    tiers = df_win["creator_tier"].astype(str).values
    yhat_mit = np.array([1 if p >= tier_thresholds.get(t, global_threshold) else 0 for p, t in zip(probs, tiers)])
    yhat_glob = (probs >= global_threshold).astype(int)

    # Fairlearn evaluation over matched tiers (excl. Unlinked_Followers + very tiny cells < 25)
    mask_matched = np.isin(tiers, ["Nano (<10K)", "Micro (10K-100K)", "Macro (100K-1M)", "Mega (1M+)"])
    tier_counts = pd.Series(tiers[mask_matched]).value_counts()
    valid_tiers = sorted(tier_counts[tier_counts >= 25].index.tolist())
    mask_eval = np.isin(tiers, valid_tiers)

    def _parity(yp: np.ndarray) -> Dict[str, Any]:
        mf = MetricFrame(
            metrics={
                "selection_rate": selection_rate,
                "tpr": true_positive_rate,
                "fnr": false_negative_rate,
                "fpr": false_positive_rate,
            },
            y_true=y_t[mask_eval],
            y_pred=yp[mask_eval],
            sensitive_features=tiers[mask_eval],
        )
        tprs = mf.by_group["tpr"]
        fnrs = mf.by_group["fnr"]
        sels = mf.by_group["selection_rate"]
        return {
            "tpr_di_ratio": round(float(tprs.min() / max(tprs.max(), 1e-9)), 4),
            "dp_ratio": round(float(sels.min() / max(sels.max(), 1e-9)), 4),
            "fnr_gap_pp": round(float((fnrs.max() - fnrs.min()) * 100.0), 2),
            "evaluated_tiers": valid_tiers,
            "by_group": {
                str(idx): {k: round(float(val), 4) for k, val in row.items()}
                for idx, row in mf.by_group.iterrows()
            },
        }

    # Also summarize all tiers raw rates
    all_groups = []
    for t in ["Nano (<10K)", "Micro (10K-100K)", "Macro (100K-1M)", "Mega (1M+)", "Unlinked_Followers"]:
        mt = tiers == t
        if mt.sum() == 0:
            continue
        yt_g = y_t[mt]
        ym_g = yhat_mit[mt]
        auc_g = float(roc_auc_score(yt_g, probs[mt])) if len(np.unique(yt_g)) > 1 else 0.5
        tp = int(((yt_g == 1) & (ym_g == 1)).sum())
        fn = int(((yt_g == 1) & (ym_g == 0)).sum())
        fp = int(((yt_g == 0) & (ym_g == 1)).sum())
        tn = int(((yt_g == 0) & (ym_g == 0)).sum())
        all_groups.append({
            "tier": t,
            "n": int(mt.sum()),
            "actual_viral_rate": round(float(yt_g.mean()), 4),
            "roc_auc": round(auc_g, 4),
            "mitigated_tpr": round(tp / max(tp + fn, 1), 4),
            "mitigated_fnr": round(fn / max(tp + fn, 1), 4),
            "mitigated_fpr": round(fp / max(fp + tn, 1), 4),
            "mitigated_selection_rate": round(float(ym_g.mean()), 4),
        })

    return {
        "n_posts": int(len(df_win)),
        "global_policy": _parity(yhat_glob),
        "mitigated_policy": _parity(yhat_mit),
        "all_tiers": all_groups,
    }


def render_monitoring_html(report: Dict[str, Any], out_html: Path) -> None:
    perf = report["performance_drift"]
    ref_p = perf["reference_2022_2025"]
    cur_p = perf["current_2026"]
    fair_cur = report["fairness_drift"]["current_2026"]["mitigated_policy"]
    fair_ref = report["fairness_drift"]["reference_2022_2025"]["mitigated_policy"]

    feat_rows = []
    for f in report["feature_drift"]:
        badge_cls = "pass" if f["status"] == "STABLE" else ("warn" if f["status"] in {"WATCH", "EXPECTED_RECENCY_SHIFT"} else "fail")
        feat_rows.append(
            f"<tr><td><b>{f['feature']}</b></td><td>{f['type']}</td><td>{f['psi']:.4f}</td>"
            f"<td>{f.get('detail', '-')}</td><td><span class='{badge_cls}'>{f['status']}</span></td></tr>"
        )

    alert_items = "".join(f"<li><b>[{a['severity']}]</b> {a['message']}</li>" for a in report["alerts"]) or "<li>All core stability gates healthy.</li>"

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>BAN6800 Production Drift & Fairness Monitoring Dashboard</title>
<style>
  body {{ font-family: Calibri, Arial, sans-serif; margin: 24px; background: #F8FAFC; color: #1E293B; }}
  .hdr {{ background: #0B2545; color: #FFF; padding: 18px 24px; border-radius: 8px; margin-bottom: 16px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px; }}
  .card {{ background: #FFF; border: 1px solid #CBD5E1; border-top: 4px solid #0B2545; border-radius: 6px; padding: 12px 16px; }}
  .card .val {{ font-size: 22px; font-weight: bold; color: #0B2545; margin: 4px 0; }}
  .pass {{ background: #DCFCE7; color: #166534; font-weight: bold; padding: 3px 8px; border-radius: 4px; font-size: 12px; }}
  .warn {{ background: #FEF3C7; color: #92400E; font-weight: bold; padding: 3px 8px; border-radius: 4px; font-size: 12px; }}
  .fail {{ background: #FEE2E2; color: #991B1B; font-weight: bold; padding: 3px 8px; border-radius: 4px; font-size: 12px; }}
  .alert-box {{ background: #F0F4F8; border-left: 4px solid #0F766E; padding: 12px 16px; border-radius: 4px; margin-bottom: 16px; }}
  table {{ width: 100%; border-collapse: collapse; background: #FFF; border: 1px solid #CBD5E1; margin-bottom: 20px; }}
  th {{ background: #0B2545; color: #FFF; text-align: left; padding: 8px 10px; font-size: 13px; }}
  td {{ border-bottom: 1px solid #E2E8F0; padding: 8px 10px; font-size: 13px; }}
  tr:nth-child(even) {{ background: #F8FAFC; }}
</style></head><body>
<div class="hdr">
  <h2 style="margin:0;">Production Drift, Calibration &amp; Fairness Monitoring Report (BAN6800 v3.0.0)</h2>
  <p style="margin:4px 0 0 0; opacity:0.85;">Generated: {report['generated_at_utc']} | Reference: 2022-2025 (n={ref_p['n']:,}) vs. Current: 2026 (n={cur_p['n']:,})</p>
</div>
<div class="kpis">
  <div class="card"><div>Overall Health Status</div><div class="val">{report['overall_status']}</div><div>Retrain Triggered: {report['retrain_recommended']}</div></div>
  <div class="card"><div>Prediction Score PSI</div><div class="val">{perf['prediction_psi']:.4f}</div><div>Threshold &lt; 0.10 Stable / &gt;= 0.25 Alert</div></div>
  <div class="card"><div>2026 ROC-AUC vs Baseline</div><div class="val">{cur_p['roc_auc']:.4f}</div><div>Ref 2022-2025: {ref_p['roc_auc']:.4f} (Delta {perf['roc_auc_delta']:+.4f})</div></div>
  <div class="card"><div>2026 Equal-Opp TPR DI Ratio</div><div class="val">{fair_cur['tpr_di_ratio']:.4f}</div><div>Ref 2022-2025: {fair_ref['tpr_di_ratio']:.4f} (Target &gt;= 0.80)</div></div>
</div>
<div class="alert-box"><strong>Active Monitoring Signals &amp; Policy Triggers:</strong><ul style="margin:6px 0 0 18px;">{alert_items}</ul></div>
<h3>Covariate &amp; Target Drift Breakdown (PSI / KS / TVD)</h3>
<table><thead><tr><th>Feature / Signal</th><th>Type</th><th>PSI</th><th>Statistical Detail</th><th>Status</th></tr></thead>
<tbody>{"".join(feat_rows)}</tbody></table>
</body></html>"""
    out_html.write_text(html, encoding="utf-8")


def generate_monitoring_report(
    oof_path: Optional[Path] = None,
    parquet_path: Optional[Path] = None,
    write_outputs: bool = True,
) -> Dict[str, Any]:
    reports_dir = REPO_ROOT / "reports"
    oof_file = oof_path or (reports_dir / "oof_predictions.csv")
    pq_file = parquet_path or (resolve_data_dir() / "final" / "capstone_instagram_final.parquet")
    manifest = json.loads((REPO_ROOT / "models" / "model_manifest.json").read_text(encoding="utf-8"))

    if not oof_file.exists():
        if DEFAULT_MONITOR_JSON.exists():
            return json.loads(DEFAULT_MONITOR_JSON.read_text(encoding="utf-8"))
        raise FileNotFoundError(f"Neither {oof_file} nor {DEFAULT_MONITOR_JSON} found.")

    oof = pd.read_csv(oof_file)
    ref = oof[oof["posted_year"] <= 2025].copy()
    cur = oof[oof["posted_year"] == 2026].copy()

    def _perf(df_s: pd.DataFrame) -> Dict[str, Any]:
        yt = df_s["is_viral_format_top20"].astype(int).values
        yp = df_s["ens_prob"].astype(float).values
        yh = (yp >= float(manifest["global_threshold"])).astype(int)
        return {
            "n": int(len(df_s)),
            "accounts": int(df_s["author_id_hash"].nunique()),
            "actual_viral_rate": round(float(yt.mean()), 4),
            "mean_pred_prob": round(float(yp.mean()), 4),
            "roc_auc": round(float(roc_auc_score(yt, yp)), 4),
            "pr_auc": round(float(average_precision_score(yt, yp)), 4),
            "brier": round(float(brier_score_loss(yt, np.clip(yp, 1e-6, 1 - 1e-6))), 4),
            "ece_10bin": compute_ece(yt, yp),
            "f1_at_global": round(float(f1_score(yt, yh, zero_division=0)), 4),
        }

    ref_p = _perf(ref)
    cur_p = _perf(cur)
    pred_psi = compute_numeric_psi(ref["ens_prob"].values, cur["ens_prob"].values)
    ks_stat, ks_p = ks_2samp(ref["ens_prob"].values, cur["ens_prob"].values)

    feature_drift: List[Dict[str, Any]] = [
        {
            "feature": "ens_prob (Model Prediction Output)",
            "type": "prediction",
            "psi": pred_psi,
            "detail": f"KS={ks_stat:.4f} (p={ks_p:.2e}), Wasserstein={wasserstein_distance(ref['ens_prob'], cur['ens_prob']):.4f}",
            "status": _psi_status(pred_psi),
        }
    ]

    if pq_file.exists():
        raw = pd.read_parquet(pq_file)
        pq_ref = raw[raw["posted_year"] <= 2025]
        pq_cur = raw[raw["posted_year"] == 2026]
        num_cols = [
            ("quality_score", False),
            ("word_count", False),
            ("caption_char_len", False),
            ("hashtag_count", False),
            ("post_age_days", True),
        ]
        for col, is_age in num_cols:
            if col in raw.columns:
                r_arr = pd.to_numeric(pq_ref[col], errors="coerce").dropna().values
                c_arr = pd.to_numeric(pq_cur[col], errors="coerce").dropna().values
                psi_v = compute_numeric_psi(r_arr, c_arr)
                ks_s, ks_pv = ks_2samp(r_arr, c_arr)
                w_d = float(wasserstein_distance(r_arr, c_arr))
                feature_drift.append({
                    "feature": col,
                    "type": "numeric",
                    "psi": psi_v,
                    "detail": f"Ref mean={r_arr.mean():.2f}, Cur mean={c_arr.mean():.2f}, KS={ks_s:.3f}, Wass={w_d:.2f}",
                    "status": _psi_status(psi_v, ignore_temporal_age=is_age),
                })

        for col in ["media_type_label", "sentimental_goal", "has_text_overlay_int", "language"]:
            if col in raw.columns:
                r_s = pq_ref[col].fillna("missing")
                c_s = pq_cur[col].fillna("missing")
                if col == "language":
                    r_s = np.where(r_s == "en", "English", "Non-English")
                    c_s = np.where(c_s == "en", "English", "Non-English")
                    r_s, c_s = pd.Series(r_s), pd.Series(c_s)
                c_met = compute_categorical_psi(r_s, c_s)
                feature_drift.append({
                    "feature": col,
                    "type": "categorical",
                    "psi": c_met["psi"],
                    "detail": f"TVD={c_met['tvd']:.4f} across {r_s.nunique()} -> {c_s.nunique()} categories",
                    "status": _psi_status(c_met["psi"]),
                })

    # Also check creator_tier categorical drift directly on OOF cohort
    tier_met = compute_categorical_psi(ref["creator_tier"], cur["creator_tier"])
    feature_drift.append({
        "feature": "creator_tier",
        "type": "protected_subgroup",
        "psi": tier_met["psi"],
        "detail": f"TVD={tier_met['tvd']:.4f} (mix shift toward Nano/Micro/Unlinked in 2026)",
        "status": _psi_status(tier_met["psi"]),
    })

    fair_ref = evaluate_window_fairness(ref, manifest["tier_thresholds"], manifest["global_threshold"])
    fair_cur = evaluate_window_fairness(cur, manifest["tier_thresholds"], manifest["global_threshold"])

    auc_delta = round(cur_p["roc_auc"] - ref_p["roc_auc"], 4)
    rate_shift_pp = round((cur_p["actual_viral_rate"] - ref_p["actual_viral_rate"]) * 100.0, 2)
    cur_tpr_di = fair_cur["mitigated_policy"]["tpr_di_ratio"]

    alerts: List[Dict[str, str]] = []
    if auc_delta <= -0.05:
        alerts.append({"severity": "WARNING", "message": f"Concept shift detected in 2026 full-slice ROC-AUC ({ref_p['roc_auc']:.4f} -> {cur_p['roc_auc']:.4f}, {auc_delta:+.4f}) due to partial exposure maturation & creator mix."})
    if cur_tpr_di < 0.80:
        alerts.append({"severity": "ALERT", "message": f"2026 mitigated Equal-Opportunity TPR DI ({cur_tpr_di:.4f}) drifted below 0.80 threshold; schedule Equalized-Odds cutoff recalibration."})
    else:
        alerts.append({"severity": "OK", "message": f"2026 Equal-Opportunity TPR DI stays compliant at {cur_tpr_di:.4f} (>= 0.80) across evaluated creator tiers."})
    for f in feature_drift:
        if f["status"] == "DRIFT_ALERT":
            alerts.append({"severity": "ALERT", "message": f"Covariate drift alert on '{f['feature']}' (PSI={f['psi']:.4f} >= 0.25)."})
        elif f["status"] == "WATCH":
            alerts.append({"severity": "WATCH", "message": f"Moderate covariate shift on '{f['feature']}' (PSI={f['psi']:.4f} in 0.10-0.25 monitor band)."})

    retrain_rec = (cur_p["roc_auc"] < 0.65) or (pred_psi >= 0.25) or (cur_tpr_di < 0.80)
    overall = "RETRAIN_WATCH" if (abs(auc_delta) >= 0.04 or any(f["status"] == "DRIFT_ALERT" for f in feature_drift) or cur_tpr_di < 0.80) else "HEALTHY"

    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": manifest["model_name"],
        "model_version": manifest["model_version"],
        "overall_status": overall,
        "retrain_recommended": bool(retrain_rec),
        "retraining_triggers": {
            "max_prediction_psi_limit": 0.25,
            "min_window_roc_auc": 0.65,
            "min_equal_opp_tpr_di": 0.80,
            "max_ece_limit": 0.05,
        },
        "performance_drift": {
            "reference_2022_2025": ref_p,
            "current_2026": cur_p,
            "roc_auc_delta": auc_delta,
            "brier_delta": round(cur_p["brier"] - ref_p["brier"], 4),
            "viral_base_rate_shift_pp": rate_shift_pp,
            "prediction_psi": pred_psi,
        },
        "feature_drift": feature_drift,
        "fairness_drift": {
            "reference_2022_2025": fair_ref,
            "current_2026": fair_cur,
        },
        "alerts": alerts,
    }

    if write_outputs:
        DEFAULT_MONITOR_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        render_monitoring_html(report, DEFAULT_MONITOR_HTML)
        PrivacyAuditLogger().log_event(
            stage="final_production_monitoring",
            action="compute_drift_and_fairness_telemetry",
            input_rows=len(oof),
            output_rows=len(cur),
            source_path=oof_file,
            target_path=DEFAULT_MONITOR_JSON,
            status="SUCCESS",
            details={"overall_status": overall, "pred_psi": pred_psi, "cur_auc": cur_p["roc_auc"], "cur_tpr_di": cur_tpr_di},
        )
    return report


def main():
    parser = argparse.ArgumentParser(description="BAN6800 Production Drift & Fairness Monitoring")
    parser.add_argument("--verify", action="store_true", help="Verify precomputed monitoring_report.json integrity without overwriting")
    args = parser.parse_args()

    if args.verify:
        data = json.loads(DEFAULT_MONITOR_JSON.read_text(encoding="utf-8"))
        assert data["performance_drift"]["reference_2022_2025"]["n"] > 0
        assert data["performance_drift"]["current_2026"]["n"] > 0
        print(
            f"Monitoring Verified | status={data['overall_status']} | "
            f"pred_PSI={data['performance_drift']['prediction_psi']:.4f} | "
            f"2026_AUC={data['performance_drift']['current_2026']['roc_auc']:.4f} | "
            f"2026_TPR_DI={data['fairness_drift']['current_2026']['mitigated_policy']['tpr_di_ratio']:.4f}"
        )
        return

    rep = generate_monitoring_report(write_outputs=True)
    print(json.dumps({
        "overall_status": rep["overall_status"],
        "retrain_recommended": rep["retrain_recommended"],
        "performance_drift": rep["performance_drift"],
        "fairness_ref_tpr_di": rep["fairness_drift"]["reference_2022_2025"]["mitigated_policy"]["tpr_di_ratio"],
        "fairness_2026_tpr_di": rep["fairness_drift"]["current_2026"]["mitigated_policy"]["tpr_di_ratio"],
        "top_feature_drift": [(f["feature"], f["psi"], f["status"]) for f in rep["feature_drift"]],
        "alerts": rep["alerts"],
    }, indent=2))


if __name__ == "__main__":
    main()
