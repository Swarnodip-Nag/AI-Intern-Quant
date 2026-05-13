"""
eval_suite.py — Pre-training evaluation suite for the NIFTY 50 signal pod.

This module MUST be committed BEFORE the first training run.
Metrics with specific threshold values (committed before training):
  Directional accuracy (per 5-day window)   >= 0.40
  Output schema pass rate                    >= 0.95
  Parse failure rate                         < 0.05
  Conviction calibration error               < 0.20
  Suppression rate (expected range)          0.05 - 0.40
  Downgrade rate (expected range)            0.10 - 0.50
"""
import json, logging
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from src.config import (
    EVAL_THRESHOLDS, VIX_HIGH_THRESHOLD, BOOTSTRAP_SAMPLES,
    REASON_ADX_BELOW_THRESHOLD, REASON_PARSE_FAILURE,
    REASON_LOW_CONVICTION, EVAL_RESULTS_DIR,
)
from src.schema import validate_signal

logger = logging.getLogger(__name__)

@dataclass
class MetricResult:
    name: str; value: float; ci_lower: float = 0.0; ci_upper: float = 0.0
    threshold: Optional[float] = None; threshold_type: str = "min"; passed: bool = True
    def __post_init__(self):
        if self.threshold is not None:
            self.passed = self.value >= self.threshold if self.threshold_type == "min" else self.value <= self.threshold
    def __repr__(self):
        s = "PASS" if self.passed else "FAIL"
        return f"[{s}] {self.name}: {self.value:.4f} [{self.ci_lower:.4f}, {self.ci_upper:.4f}]"

@dataclass
class WindowResult:
    window_id: int; start_date: str; end_date: str; n_samples: int
    directional_accuracy: MetricResult = None; schema_pass_rate: MetricResult = None
    parse_failure_rate: MetricResult = None; suppression_rate: float = 0.0
    downgrade_rate: float = 0.0; n_suppressed: int = 0; n_downgraded: int = 0
    n_parse_failures: int = 0; is_high_vix: bool = False; mean_vix: float = 0.0

@dataclass
class EvalReport:
    window_results: list = field(default_factory=list)
    overall_accuracy: MetricResult = None; overall_schema_rate: MetricResult = None
    overall_parse_failure_rate: MetricResult = None; overall_suppression_rate: MetricResult = None
    overall_downgrade_rate: MetricResult = None; conviction_calibration: MetricResult = None
    conviction_bins: dict = field(default_factory=dict)
    high_vix_results: dict = field(default_factory=dict)
    low_vix_results: dict = field(default_factory=dict)
    all_passed: bool = False

def bootstrap_ci(values, stat_fn=np.mean, n_bootstrap=BOOTSTRAP_SAMPLES, alpha=0.05):
    if len(values) == 0: return 0.0, 0.0, 0.0
    rng = np.random.default_rng(42)
    boot = [stat_fn(rng.choice(values, size=len(values), replace=True)) for _ in range(n_bootstrap)]
    return float(stat_fn(values)), float(np.percentile(boot, 100*alpha/2)), float(np.percentile(boot, 100*(1-alpha/2)))

def compute_directional_accuracy(predictions, labels):
    if not predictions: return MetricResult("directional_accuracy", 0.0)
    correct = np.array([1.0 if p == l else 0.0 for p, l in zip(predictions, labels)])
    pt, lo, hi = bootstrap_ci(correct)
    return MetricResult("directional_accuracy", pt, lo, hi, EVAL_THRESHOLDS["directional_accuracy_min"], "min")

def compute_schema_pass_rate(outputs):
    if not outputs: return MetricResult("schema_pass_rate", 0.0)
    valid = np.array([1.0 if validate_signal(o)[0] else 0.0 for o in outputs])
    pt, lo, hi = bootstrap_ci(valid)
    return MetricResult("schema_pass_rate", pt, lo, hi, EVAL_THRESHOLDS["schema_pass_rate_min"], "min")

def compute_parse_failure_rate(reason_codes):
    if not reason_codes: return MetricResult("parse_failure_rate", 0.0)
    fails = np.array([1.0 if r == REASON_PARSE_FAILURE else 0.0 for r in reason_codes])
    pt, lo, hi = bootstrap_ci(fails)
    return MetricResult("parse_failure_rate", pt, lo, hi, EVAL_THRESHOLDS["parse_failure_rate_max"], "max")

def compute_suppression_rate(reason_codes):
    if not reason_codes: return MetricResult("suppression_rate", 0.0)
    s = np.array([1.0 if r == REASON_ADX_BELOW_THRESHOLD else 0.0 for r in reason_codes])
    pt, lo, hi = bootstrap_ci(s)
    return MetricResult("suppression_rate", pt, lo, hi)

def compute_downgrade_rate(reason_codes):
    if not reason_codes: return MetricResult("downgrade_rate", 0.0)
    d = np.array([1.0 if r == REASON_LOW_CONVICTION else 0.0 for r in reason_codes])
    pt, lo, hi = bootstrap_ci(d)
    return MetricResult("downgrade_rate", pt, lo, hi)

def compute_conviction_calibration(convictions, correct, n_bins=5):
    if not convictions: return MetricResult("conviction_calibration_error", 0.0), {}
    convictions, correct = np.array(convictions), np.array(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1); details = {}; errors = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i+1]
        mask = (convictions >= lo) & (convictions < hi if i < n_bins-1 else convictions <= hi)
        n = mask.sum()
        if n > 0:
            mc, aa = convictions[mask].mean(), correct[mask].mean()
            ce = abs(mc - aa); errors.append(ce)
            details[f"{lo:.2f}-{hi:.2f}"] = {"n": int(n), "mean_conviction": float(mc), "actual_accuracy": float(aa), "calibration_error": float(ce)}
        else:
            details[f"{lo:.2f}-{hi:.2f}"] = {"n": 0, "mean_conviction": None, "actual_accuracy": None, "calibration_error": None}
    mce = float(np.mean(errors)) if errors else 0.0
    return MetricResult("conviction_calibration_error", mce, threshold=EVAL_THRESHOLDS["conviction_calibration_max_error"], threshold_type="max"), details

def evaluate_window(window_id, predictions, labels, reason_codes, vix_values, start_date, end_date):
    n = len(predictions)
    pd_ = [p.get("direction", "NEUTRAL") for p in predictions]
    return WindowResult(
        window_id=window_id, start_date=start_date, end_date=end_date, n_samples=n,
        directional_accuracy=compute_directional_accuracy(pd_, labels),
        schema_pass_rate=compute_schema_pass_rate(predictions),
        parse_failure_rate=compute_parse_failure_rate(reason_codes),
        suppression_rate=sum(1 for r in reason_codes if r == REASON_ADX_BELOW_THRESHOLD) / max(n,1),
        downgrade_rate=sum(1 for r in reason_codes if r == REASON_LOW_CONVICTION) / max(n,1),
        n_suppressed=sum(1 for r in reason_codes if r == REASON_ADX_BELOW_THRESHOLD),
        n_downgraded=sum(1 for r in reason_codes if r == REASON_LOW_CONVICTION),
        n_parse_failures=sum(1 for r in reason_codes if r == REASON_PARSE_FAILURE),
        is_high_vix=float(np.mean(vix_values)) > VIX_HIGH_THRESHOLD if vix_values else False,
        mean_vix=float(np.mean(vix_values)) if vix_values else 0.0,
    )

def generate_eval_report(all_predictions, all_labels, all_reason_codes, all_convictions, all_vix_values, window_assignments, window_dates):
    report = EvalReport()
    for w in sorted(set(window_assignments)):
        mask = [i for i, wa in enumerate(window_assignments) if wa == w]
        wr = evaluate_window(w, [all_predictions[i] for i in mask], [all_labels[i] for i in mask],
            [all_reason_codes[i] for i in mask], [all_vix_values[i] for i in mask],
            window_dates[w][0] if w < len(window_dates) else "?", window_dates[w][1] if w < len(window_dates) else "?")
        report.window_results.append(wr)
    all_pd = [p.get("direction", "NEUTRAL") for p in all_predictions]
    report.overall_accuracy = compute_directional_accuracy(all_pd, all_labels)
    report.overall_schema_rate = compute_schema_pass_rate(all_predictions)
    report.overall_parse_failure_rate = compute_parse_failure_rate(all_reason_codes)
    report.overall_suppression_rate = compute_suppression_rate(all_reason_codes)
    report.overall_downgrade_rate = compute_downgrade_rate(all_reason_codes)
    correct_flags = [p == l for p, l in zip(all_pd, all_labels)]
    report.conviction_calibration, report.conviction_bins = compute_conviction_calibration(all_convictions, correct_flags)
    for label, threshold_fn, key in [("high", lambda v: v > VIX_HIGH_THRESHOLD, "high_vix_results"), ("low", lambda v: v <= VIX_HIGH_THRESHOLD, "low_vix_results")]:
        idxs = [i for i, v in enumerate(all_vix_values) if threshold_fn(v)]
        if idxs:
            setattr(report, key, {"n_samples": len(idxs),
                "accuracy": compute_directional_accuracy([all_pd[i] for i in idxs], [all_labels[i] for i in idxs]),
                "suppression_rate": compute_suppression_rate([all_reason_codes[i] for i in idxs]),
                "downgrade_rate": compute_downgrade_rate([all_reason_codes[i] for i in idxs])})
    report.all_passed = all([report.overall_accuracy.passed, report.overall_schema_rate.passed, report.overall_parse_failure_rate.passed, report.conviction_calibration.passed])
    return report

def print_eval_report(report):
    lines = ["="*70, "NIFTY SIGNAL POD - WALK-FORWARD EVALUATION REPORT", "="*70, "\n-- Overall Metrics --"]
    for m in [report.overall_accuracy, report.overall_schema_rate, report.overall_parse_failure_rate, report.overall_suppression_rate, report.overall_downgrade_rate, report.conviction_calibration]:
        lines.append(f"  {m}")
    lines.append(f"\n  All thresholds passed: {'YES' if report.all_passed else 'NO'}")
    lines.append("\n-- Window-Level Results --")
    for wr in report.window_results:
        vt = " [HIGH-VIX]" if wr.is_high_vix else ""
        lines.append(f"  Window {wr.window_id}: {wr.start_date} -> {wr.end_date} (n={wr.n_samples}){vt}")
        lines.append(f"    {wr.directional_accuracy}")
        lines.append(f"    Suppressed: {wr.n_suppressed} ({wr.suppression_rate:.2%}), Downgraded: {wr.n_downgraded} ({wr.downgrade_rate:.2%}), Parse fails: {wr.n_parse_failures}, Mean VIX: {wr.mean_vix:.1f}")
    lines.append("\n-- Conviction Calibration Bins --")
    for bn, d in report.conviction_bins.items():
        if d["n"] > 0:
            lines.append(f"  [{bn}] n={d['n']:3d}, mean_conv={d['mean_conviction']:.3f}, actual_acc={d['actual_accuracy']:.3f}, cal_err={d['calibration_error']:.3f}")
    lines.append("\n-- VIX-Regime Analysis --")
    for label, res in [("High", report.high_vix_results), ("Low", report.low_vix_results)]:
        if res: lines.append(f"  {label}-VIX: n={res['n_samples']}, {res['accuracy']}")
    lines.append("="*70)
    out = "\n".join(lines); logger.info(out); return out

def save_eval_report(report, filename="eval_report.json"):
    def m2d(m):
        if m is None: return None
        return {"name": m.name, "value": m.value, "ci_lower": m.ci_lower, "ci_upper": m.ci_upper, "threshold": m.threshold, "passed": m.passed}
    data = {"overall": {k: m2d(getattr(report, f"overall_{k}" if k != "conviction_calibration" else k, None))
        for k in ["accuracy", "schema_rate", "parse_failure_rate", "suppression_rate", "downgrade_rate", "conviction_calibration"]},
        "conviction_bins": report.conviction_bins,
        "windows": [{"window_id": wr.window_id, "start_date": wr.start_date, "end_date": wr.end_date,
            "n_samples": wr.n_samples, "accuracy": m2d(wr.directional_accuracy),
            "suppression_rate": wr.suppression_rate, "downgrade_rate": wr.downgrade_rate,
            "is_high_vix": wr.is_high_vix, "mean_vix": wr.mean_vix} for wr in report.window_results],
        "all_passed": report.all_passed}
    path = EVAL_RESULTS_DIR / filename
    with open(path, "w") as f: json.dump(data, f, indent=2)
    return path
