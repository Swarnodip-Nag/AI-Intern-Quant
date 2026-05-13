"""
data_audit.py — Systematic audit of the instruction-format training file.

Run: python -m src.data_audit
"""
import json, sys, logging, collections
from pathlib import Path
from src.config import (
    FINETUNE_INSTRUCTIONS_FILE, MARKET_STATES_FILE,
    VALID_DIRECTIONS, VALID_HORIZONS, CONVICTION_MIN, CONVICTION_MAX,
    CONVICTION_STRING_MAP, EVAL_RESULTS_DIR,
)
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def audit_training_data(filepath=None):
    """Run a comprehensive audit of the training data file.
    Returns (findings_list, summary_dict)."""
    filepath = filepath or FINETUNE_INSTRUCTIONS_FILE
    lines = open(filepath, encoding="utf-8").readlines()
    findings = []
    directions = collections.Counter()
    horizons = collections.Counter()
    moneyness = collections.Counter()
    convictions = []
    corrupted_rows = []

    for i, line in enumerate(lines):
        row = json.loads(line)
        inp = json.loads(row["input"])
        out = json.loads(row["output"])

        # --- Direction ---
        d = out.get("direction", "")
        directions[d] += 1
        if d not in VALID_DIRECTIONS:
            findings.append({"row": i, "field": "direction", "issue": f"invalid value: {d}", "severity": "critical"})

        # --- Conviction type & range ---
        c = out.get("conviction", None)
        if isinstance(c, str):
            findings.append({"row": i, "field": "conviction", "issue": f"string type: '{c}'", "severity": "critical",
                             "detail": f"Expected float, got string. Mapped value: {CONVICTION_STRING_MAP.get(c, 'UNKNOWN')}"})
            corrupted_rows.append(i)
            try: c = float(c)
            except ValueError: c = -1.0
        convictions.append(c)
        if not (CONVICTION_MIN <= c <= CONVICTION_MAX):
            if i not in corrupted_rows:  # don't double-report
                findings.append({"row": i, "field": "conviction", "issue": f"out of range: {c}", "severity": "critical"})

        # --- Horizon ---
        h = out.get("horizon", "")
        horizons[h] += 1
        if h not in VALID_HORIZONS:
            findings.append({"row": i, "field": "horizon", "issue": f"invalid value: {h}", "severity": "critical"})

        # --- Input type checks ---
        for k in ["nifty_spot", "atm_iv", "iv_skew_25d", "pcr", "adx_14", "realized_vol_5d", "vix_india"]:
            v = inp.get(k)
            if not isinstance(v, (int, float)):
                findings.append({"row": i, "field": k, "issue": f"wrong type: {type(v).__name__}", "severity": "warning"})

        moneyness[inp.get("moneyness_band", "")] += 1

    # --- Duplicate signal_ids ---
    sids = [json.loads(json.loads(l)["output"])["signal_id"] for l in lines]
    dupes = {s: c for s, c in collections.Counter(sids).items() if c > 1}
    if dupes:
        findings.append({"row": -1, "field": "signal_id", "issue": f"{len(dupes)} duplicate signal_ids", "severity": "warning"})

    # --- Label alignment with market_states ---
    df = pd.read_parquet(MARKET_STATES_FILE)
    mismatches = 0
    for i, line in enumerate(lines):
        row = json.loads(line)
        out = json.loads(row["output"])
        ts, direction = out["generated_at"], out["direction"]
        match = df[df["timestamp"] == ts]
        if len(match) > 0 and match.iloc[0]["label"] != direction:
            mismatches += 1
            if mismatches <= 5:
                findings.append({"row": i, "field": "label_mismatch", "issue": f"train={direction}, market={match.iloc[0]['label']}", "severity": "critical"})

    # --- Check for eval window leakage ---
    df["ts"] = pd.to_datetime(df["timestamp"])
    dates = sorted(df["ts"].dt.date.unique())
    day30 = dates[29] if len(dates) >= 30 else dates[-1]
    leaks = 0
    for line in lines:
        out = json.loads(json.loads(line)["output"])
        if pd.to_datetime(out["generated_at"]).date() > day30:
            leaks += 1
    if leaks:
        findings.append({"row": -1, "field": "timestamp", "issue": f"{leaks} samples leak into eval window", "severity": "critical"})

    summary = {
        "total_samples": len(lines),
        "corrupted_conviction_rows": len(corrupted_rows),
        "corrupted_row_range": f"{min(corrupted_rows)}-{max(corrupted_rows)}" if corrupted_rows else "none",
        "direction_distribution": dict(directions),
        "horizon_distribution": dict(horizons),
        "moneyness_distribution": dict(moneyness),
        "label_mismatches": mismatches,
        "eval_window_leaks": leaks,
        "total_findings": len(findings),
        "critical_findings": sum(1 for f in findings if f["severity"] == "critical"),
    }
    return findings, summary


def main():
    logger.info("=" * 60)
    logger.info("DATA AUDIT REPORT — finetune_instructions.jsonl")
    logger.info("=" * 60)

    findings, summary = audit_training_data()

    logger.info(f"\nTotal samples: {summary['total_samples']}")
    logger.info(f"Corrupted conviction rows: {summary['corrupted_conviction_rows']} (range: {summary['corrupted_row_range']})")
    logger.info(f"Direction distribution: {summary['direction_distribution']}")
    logger.info(f"Horizon distribution: {summary['horizon_distribution']}")
    logger.info(f"Label mismatches: {summary['label_mismatches']}")
    logger.info(f"Eval window leaks: {summary['eval_window_leaks']}")
    logger.info(f"\nTotal findings: {summary['total_findings']} ({summary['critical_findings']} critical)")

    logger.info("\n--- Detailed Findings ---")
    for f in findings:
        logger.info(f"  Row {f['row']:3d} | {f['severity']:8s} | {f['field']}: {f['issue']}")

    # Save report
    report_path = EVAL_RESULTS_DIR / "data_audit_report.json"
    with open(report_path, "w") as fp:
        json.dump({"findings": findings, "summary": summary}, fp, indent=2)
    logger.info(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
