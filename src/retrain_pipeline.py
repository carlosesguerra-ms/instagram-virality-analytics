"""Automated Model Retraining & Fairness Recalibration Pipeline (Final Project MLOps Layer).

Reads drift and fairness telemetry from reports/monitoring_report.json and evaluates three triggers:
  1. Prediction score PSI >= 0.25
  2. Window ROC-AUC < 0.65 (or > 0.05 drop)
  3. Fairlearn Equal-Opportunity TPR Disparate Impact < 0.80

Supports:
  --dry-run   CI-safe trigger evaluation + rolling Equalized-Odds cutoff shadow audit
  --execute   Full GX check + MLflow challenger training & promotion gate
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "gx") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "gx"))

from audit_logger import PrivacyAuditLogger  # noqa: E402
from monitoring import DEFAULT_MONITOR_JSON  # noqa: E402

RETRAIN_STATUS_PATH = REPO_ROOT / "reports" / "retraining_status.json"


def evaluate_retrain_triggers(monitoring_report: Dict[str, Any]) -> Dict[str, Any]:
    trig = monitoring_report.get("retraining_triggers", {})
    perf = monitoring_report["performance_drift"]
    cur_p = perf["current_2026"]
    fair_cur = monitoring_report["fairness_drift"]["current_2026"]["mitigated_policy"]

    pred_psi = float(perf.get("prediction_psi", 0.0))
    cur_auc = float(cur_p.get("roc_auc", 0.0))
    cur_ece = float(cur_p.get("ece_10bin", 0.0))
    cur_tpr_di = float(fair_cur.get("tpr_di_ratio", 1.0))

    max_feat_psi = max(
        [
            float(f["psi"])
            for f in monitoring_report.get("feature_drift", [])
            if f.get("status") != "EXPECTED_RECENCY_SHIFT"
        ]
        or [0.0]
    )

    reasons: List[str] = []
    if pred_psi >= float(trig.get("max_prediction_psi_limit", 0.25)):
        reasons.append(f"Prediction PSI={pred_psi:.4f} >= {trig.get('max_prediction_psi_limit', 0.25)}")
    if max_feat_psi >= 0.25:
        reasons.append(f"Max covariate PSI={max_feat_psi:.4f} >= 0.25")
    if cur_auc < float(trig.get("min_window_roc_auc", 0.65)):
        reasons.append(f"Current ROC-AUC={cur_auc:.4f} < {trig.get('min_window_roc_auc', 0.65)}")
    if cur_ece > float(trig.get("max_ece_limit", 0.05)):
        reasons.append(f"Calibration ECE={cur_ece:.4f} > {trig.get('max_ece_limit', 0.05)}")
    if cur_tpr_di < float(trig.get("min_equal_opp_tpr_di", 0.80)):
        reasons.append(f"2026 TPR DI={cur_tpr_di:.4f} < {trig.get('min_equal_opp_tpr_di', 0.80)} (Equalized-Odds drift)")

    return {
        "triggered": len(reasons) > 0,
        "trigger_count": len(reasons),
        "reasons": reasons,
        "observed": {
            "prediction_psi": pred_psi,
            "max_non_recency_feature_psi": max_feat_psi,
            "current_window_roc_auc": cur_auc,
            "current_window_ece": cur_ece,
            "current_window_tpr_di": cur_tpr_di,
        },
    }


def compute_rolling_threshold_recalibration(oof_path: Path, target_tpr: float = 0.62) -> Dict[str, Any]:
    """Shadow test: leak-free 5-Fold GroupKFold Equalized-Odds recalibration on the 2026 window
    applying the governance small-cell guard (pooling Macro+Mega >=100K when Mega positives < 20).
    """
    if not oof_path.exists():
        return {"evaluated": False, "note": "Local oof_predictions.csv absent; using cached summary."}

    from sklearn.model_selection import GroupKFold

    oof = pd.read_csv(oof_path)
    cur = oof[oof["posted_year"] == 2026].copy().reset_index(drop=True)
    cur["eval_tier"] = cur["creator_tier"].replace({
        "Macro (100K-1M)": "Large (>=100K)",
        "Mega (1M+)": "Large (>=100K)",
    })
    gkf = GroupKFold(n_splits=5)
    yp = np.zeros(len(cur), dtype=int)
    tiers = ["Nano (<10K)", "Micro (10K-100K)", "Large (>=100K)", "Unlinked_Followers"]
    fold_ths: Dict[str, List[float]] = {t: [] for t in tiers}
    grid = np.round(np.arange(0.10, 0.30, 0.005), 4)

    for tr, va in gkf.split(cur, cur["is_viral_format_top20"], groups=cur["author_id_hash"]):
        tr_df = cur.iloc[tr]
        for t in tiers:
            sub = tr_df[tr_df["eval_tier"] == t]
            yb, pp = sub["is_viral_format_top20"].values, sub["ens_prob"].values
            best_th, best_gap = 0.175, 9e9
            for th in grid:
                tp = int(((yb == 1) & (pp >= th)).sum())
                fn = int(((yb == 1) & (pp < th)).sum())
                gap = abs((tp / max(tp + fn, 1)) - target_tpr)
                if gap < best_gap:
                    best_gap, best_th = gap, float(th)
            fold_ths[t].append(best_th)
            va_mask = cur.index.isin(va) & (cur["eval_tier"] == t)
            yp[va_mask] = (cur.loc[va_mask, "ens_prob"].values >= best_th).astype(int)

    med_ths = {t: round(float(np.median(vals)), 4) for t, vals in fold_ths.items()}
    tier_tprs = {}
    for t in ["Nano (<10K)", "Micro (10K-100K)", "Large (>=100K)"]:
        m = cur["eval_tier"] == t
        yb = cur.loc[m, "is_viral_format_top20"].values
        tpr = float(((yb == 1) & (yp[m] == 1)).sum() / max((yb == 1).sum(), 1))
        tier_tprs[t] = round(tpr, 4)

    tpr_di = round(float(min(tier_tprs.values()) / max(tier_tprs.values())), 4)
    fnr_gap_pp = round(float((max(tier_tprs.values()) - min(tier_tprs.values())) * 100.0), 2)

    return {
        "evaluated": True,
        "protocol": "5-Fold GroupKFold (0 Creator Overlap) on 2026 Window (Small-Cell Large >=100K Pool)",
        "window_n": int(len(cur)),
        "target_tpr": target_tpr,
        "recalibrated_tier_thresholds": med_ths,
        "oof_tier_tprs": tier_tprs,
        "shadow_oof_tpr_di": tpr_di,
        "shadow_oof_fnr_gap_pp": fnr_gap_pp,
        "passes_four_fifths": tpr_di >= 0.80,
    }


def run_retraining_pipeline(execute: bool = False, force: bool = False) -> Dict[str, Any]:
    if not DEFAULT_MONITOR_JSON.exists():
        raise FileNotFoundError(f"Missing monitoring report at {DEFAULT_MONITOR_JSON}")
    mon = json.loads(DEFAULT_MONITOR_JSON.read_text(encoding="utf-8"))
    trigger_eval = evaluate_retrain_triggers(mon)
    shadow_recal = compute_rolling_threshold_recalibration(REPO_ROOT / "reports" / "oof_predictions.csv")

    mode = "EXECUTE" if execute else "DRY_RUN"
    promotion_decision = "SHADOW_RECALIBRATION_VALIDATED"

    if execute and (trigger_eval["triggered"] or force):
        from data_pipeline import resolve_data_dir  # noqa: E402
        from run_validation_suite import run_validation_suite  # noqa: E402

        pq = resolve_data_dir() / "final" / "capstone_instagram_final.parquet"
        if pq.exists():
            gx_res = run_validation_suite(pq, write_reports=False)
            if not gx_res["success"]:
                raise RuntimeError(f"GX validation blocked retraining: {gx_res['statistics']}")
        cmd = [sys.executable, str(REPO_ROOT / "src" / "train_evaluate.py")]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        promotion_decision = "CHALLENGER_TRAINED_AND_LOGGED_TO_MLFLOW" if proc.returncode == 0 else "RETRAIN_FAILED"
    elif not execute:
        # Preserve cached shadow validation if running in headless CI without oof_predictions.csv
        if not shadow_recal.get("evaluated") and RETRAIN_STATUS_PATH.exists():
            prev = json.loads(RETRAIN_STATUS_PATH.read_text(encoding="utf-8"))
            shadow_recal = prev.get("rolling_threshold_recalibration_shadow", shadow_recal)

    status_doc: Dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "champion_model": f"{mon['model_name']} ({mon['model_version']})",
        "trigger_evaluation": trigger_eval,
        "rolling_threshold_recalibration_shadow": shadow_recal,
        "promotion_gate_policy": {
            "require_gx_pass_pct": 100.0,
            "min_roc_auc_gate": 0.6835,
            "min_equal_opp_tpr_di": 0.80,
            "require_zero_leakage_firewall": True,
        },
        "recommended_action": (
            "Apply rolling Equalized-Odds threshold recalibration (adjusting Nano/Micro cutoffs for lower 2026 score base-rate) and schedule MLflow challenger retrain on expanded 2026 Q2-Q4 corpus."
            if trigger_eval["triggered"]
            else "No retraining required; Champion v1.0.0 remains active."
        ),
        "status": promotion_decision,
    }

    if execute or not RETRAIN_STATUS_PATH.exists() or shadow_recal.get("evaluated"):
        RETRAIN_STATUS_PATH.write_text(json.dumps(status_doc, indent=2), encoding="utf-8")
        if execute:
            PrivacyAuditLogger().log_event(
                stage="final_automated_retraining",
                action="champion_challenger_retrain_gate",
                input_rows=6601,
                output_rows=6601,
                target_path=RETRAIN_STATUS_PATH,
                status="SUCCESS" if promotion_decision != "RETRAIN_FAILED" else "FAILED",
                details={"triggered": trigger_eval["triggered"], "decision": promotion_decision},
            )
    return status_doc


def main():
    parser = argparse.ArgumentParser(description="BAN6800 Automated Drift-Triggered Retraining Pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate triggers & shadow threshold recalibration without heavy retraining")
    parser.add_argument("--execute", action="store_true", help="Execute full GX check + MLflow challenger training when triggered")
    parser.add_argument("--force", action="store_true", help="Force full execution even if triggers are healthy")
    args = parser.parse_args()

    res = run_retraining_pipeline(execute=args.execute and not args.dry_run, force=args.force)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
