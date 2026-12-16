"""Execute the Great Expectations Data Validation Suite (instagram_virality_m3_suite)
against the Module 3 analytical Parquet and render JSON + HTML Data Docs.
"""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from audit_logger import PrivacyAuditLogger
from data_pipeline import resolve_data_dir


def _evaluate_expectation(df: pd.DataFrame, exp: Dict[str, Any]) -> Dict[str, Any]:
    etype = exp["expectation_type"]
    kw = exp["kwargs"]
    col = kw.get("column")
    passed = False
    observed = ""

    if etype == "expect_table_row_count_to_be_between":
        n = len(df)
        passed = kw["min_value"] <= n <= kw["max_value"]
        observed = f"{n:,} rows"
    elif etype == "expect_table_column_count_to_equal":
        c = df.shape[1]
        passed = c == kw["value"]
        observed = f"{c} columns"
    elif etype == "expect_column_to_not_exist":
        passed = col not in df.columns
        observed = "Absent (PII stripped)" if passed else "PRESENT (VIOLATION)"
    elif etype == "expect_column_values_to_be_unique":
        dups = int(df[col].duplicated().sum())
        passed = dups == 0
        observed = f"{df[col].nunique():,} unique / {dups} duplicates"
    elif etype == "expect_column_values_to_not_be_null":
        nulls = int(df[col].isna().sum())
        passed = nulls == 0
        observed = f"{nulls} nulls (100.0% complete)" if nulls == 0 else f"{nulls} nulls"
    elif etype == "expect_column_values_to_match_regex":
        rx = re.compile(kw["regex"])
        s = df[col].astype(str)
        bad = int((~s.str.match(rx)).sum())
        passed = bad == 0
        observed = f"{len(s) - bad:,}/{len(s):,} match {kw['regex']}"
    elif etype == "expect_column_values_to_be_in_set":
        vals = set(df[col].dropna().unique().tolist())
        allowed = set(kw["value_set"])
        passed = vals.issubset(allowed) and len(vals) > 0
        observed = f"Values={sorted(vals)}"
    elif etype == "expect_column_values_to_be_between":
        s = pd.to_numeric(df[col].dropna(), errors="coerce")
        mn, mx = float(s.min()), float(s.max())
        passed = (mn >= kw["min_value"]) and (mx <= kw["max_value"])
        observed = f"min={mn:.2f}, max={mx:.2f}"

    return {
        "expectation_type": etype,
        "column": col or "(table)",
        "kwargs": kw,
        "success": bool(passed),
        "observed_value": observed,
    }


def render_data_docs_html(summary: Dict[str, Any], out_html: Path) -> None:
    rows_html = []
    for i, r in enumerate(summary["results"], 1):
        badge = '<span class="pass">PASS</span>' if r["success"] else '<span class="fail">FAIL</span>'
        rows_html.append(
            f"<tr><td>{i}</td><td>{badge}</td><td><code>{r['expectation_type']}</code></td>"
            f"<td><b>{r['column']}</b></td><td>{r['observed_value']}</td></tr>"
        )
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Great Expectations Data Docs — {summary['suite_name']}</title>
<style>
  body {{ font-family: Calibri, Arial, sans-serif; margin: 24px; background: #F8FAFC; color: #1E293B; }}
  .hdr {{ background: #0B2545; color: #FFF; padding: 18px 24px; border-radius: 8px; margin-bottom: 16px; }}
  .kpi {{ display: flex; gap: 14px; margin-bottom: 16px; }}
  .card {{ background: #FFF; border: 1px solid #CBD5E1; border-radius: 6px; padding: 12px 18px; flex: 1; }}
  .card .num {{ font-size: 24px; font-weight: bold; color: #0B2545; }}
  .pass {{ background: #DCFCE7; color: #166534; font-weight: bold; padding: 3px 8px; border-radius: 4px; font-size: 12px; }}
  .fail {{ background: #FEE2E2; color: #991B1B; font-weight: bold; padding: 3px 8px; border-radius: 4px; font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; background: #FFF; border: 1px solid #CBD5E1; }}
  th {{ background: #0B2545; color: #FFF; text-align: left; padding: 9px 10px; font-size: 13px; }}
  td {{ border-bottom: 1px solid #E2E8F0; padding: 8px 10px; font-size: 13px; }}
  tr:nth-child(even) {{ background: #F8FAFC; }}
</style></head><body>
<div class="hdr">
  <h2 style="margin:0;">Great Expectations Data Docs — Validation Report</h2>
  <p style="margin:4px 0 0 0; opacity:0.85;">Suite: {summary['suite_name']} | Asset: {summary['asset_path']} | Evaluated: {summary['evaluated_at_utc']}</p>
</div>
<div class="kpi">
  <div class="card"><div>Validation Status</div><div class="num" style="color:#166534;">{"PASSED" if summary["success"] else "FAILED"}</div></div>
  <div class="card"><div>Expectations Evaluated</div><div class="num">{summary['statistics']['evaluated_expectations']}</div></div>
  <div class="card"><div>Successful Expectations</div><div class="num">{summary['statistics']['successful_expectations']}</div></div>
  <div class="card"><div>Success Rate</div><div class="num">{summary['statistics']['success_percent']:.1f}%</div></div>
</div>
<table><thead><tr><th>#</th><th>Status</th><th>Expectation Type</th><th>Target Column</th><th>Observed Value on Live Parquet</th></tr></thead>
<tbody>{"".join(rows_html)}</tbody></table></body></html>"""
    out_html.write_text(html, encoding="utf-8")


def run_validation_suite(parquet_path: Path = None, write_reports: bool = True) -> Dict[str, Any]:
    suite_file = REPO_ROOT / "gx" / "expectations" / "instagram_virality_m3_suite.json"
    suite = json.loads(suite_file.read_text(encoding="utf-8"))

    data_dir = resolve_data_dir()
    target = Path(parquet_path) if parquet_path else (data_dir / "final" / "capstone_instagram_final.parquet")
    df = pd.read_parquet(target)

    results = [_evaluate_expectation(df, e) for e in suite["expectations"]]
    n_ok = sum(1 for r in results if r["success"])
    n_tot = len(results)

    summary: Dict[str, Any] = {
        "suite_name": suite["expectation_suite_name"],
        "asset_path": target.name,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "success": n_ok == n_tot,
        "statistics": {
            "evaluated_expectations": n_tot,
            "successful_expectations": n_ok,
            "unsuccessful_expectations": n_tot - n_ok,
            "success_percent": round(100.0 * n_ok / n_tot, 2),
        },
        "results": results,
    }

    if write_reports:
        reports_dir = REPO_ROOT / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        out_json = reports_dir / "gx_validation_results.json"
        out_html = reports_dir / "gx_data_docs.html"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        render_data_docs_html(summary, out_html)

        PrivacyAuditLogger().log_event(
            stage="stage5_great_expectations",
            action="validate_data_contract",
            input_rows=len(df),
            output_rows=len(df),
            source_path=target,
            target_path=out_json,
            status="SUCCESS" if summary["success"] else "FAILED",
            details=summary["statistics"],
        )
    return summary


if __name__ == "__main__":
    res = run_validation_suite()
    print(f"GX Validation: {'PASSED' if res['success'] else 'FAILED'} "
          f"({res['statistics']['successful_expectations']}/{res['statistics']['evaluated_expectations']})")
