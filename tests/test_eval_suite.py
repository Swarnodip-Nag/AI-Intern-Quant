"""test_eval_suite.py — Tests for the evaluation suite metrics."""
import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.eval_suite import (
    bootstrap_ci, compute_directional_accuracy, compute_schema_pass_rate,
    compute_parse_failure_rate, compute_conviction_calibration,
    MetricResult, evaluate_window, generate_eval_report,
)
from src.config import REASON_SIGNAL_PASSED, REASON_PARSE_FAILURE, REASON_ADX_BELOW_THRESHOLD, REASON_LOW_CONVICTION


class TestBootstrapCI:
    def test_perfect_accuracy(self):
        vals = np.ones(100)
        pt, lo, hi = bootstrap_ci(vals)
        assert pt == 1.0
        assert lo == 1.0

    def test_zero_accuracy(self):
        vals = np.zeros(100)
        pt, lo, hi = bootstrap_ci(vals)
        assert pt == 0.0

    def test_mixed_returns_reasonable_ci(self):
        vals = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1])
        pt, lo, hi = bootstrap_ci(vals)
        assert 0.3 < pt < 0.9
        assert lo <= pt <= hi

    def test_empty_array(self):
        pt, lo, hi = bootstrap_ci(np.array([]))
        assert pt == 0.0


class TestDirectionalAccuracy:
    def test_perfect_predictions(self):
        preds = ["CE", "PE", "NEUTRAL", "CE"]
        labels = ["CE", "PE", "NEUTRAL", "CE"]
        result = compute_directional_accuracy(preds, labels)
        assert result.value == 1.0
        assert result.passed

    def test_zero_accuracy(self):
        preds = ["CE", "CE", "CE"]
        labels = ["PE", "PE", "PE"]
        result = compute_directional_accuracy(preds, labels)
        assert result.value == 0.0
        assert not result.passed  # below 0.40 threshold

    def test_partial_accuracy(self):
        preds = ["CE", "PE", "NEUTRAL"]
        labels = ["CE", "CE", "NEUTRAL"]
        result = compute_directional_accuracy(preds, labels)
        assert 0.5 < result.value < 0.8  # ~2/3

    def test_empty_predictions(self):
        result = compute_directional_accuracy([], [])
        assert result.value == 0.0


class TestSchemaPassRate:
    def test_all_valid(self):
        outputs = [
            {"direction": "CE", "conviction": 0.5, "horizon": "intraday", "signal_id": "x", "generated_at": "t"},
            {"direction": "PE", "conviction": 0.7, "horizon": "next_session", "signal_id": "y", "generated_at": "t"},
        ]
        result = compute_schema_pass_rate(outputs)
        assert result.value == 1.0

    def test_invalid_output(self):
        outputs = [
            {"direction": "INVALID", "conviction": 0.5, "horizon": "intraday", "signal_id": "x", "generated_at": "t"},
        ]
        result = compute_schema_pass_rate(outputs)
        assert result.value == 0.0


class TestParseFailureRate:
    def test_no_failures(self):
        codes = [REASON_SIGNAL_PASSED, REASON_SIGNAL_PASSED]
        result = compute_parse_failure_rate(codes)
        assert result.value == 0.0
        assert result.passed

    def test_all_failures(self):
        codes = [REASON_PARSE_FAILURE, REASON_PARSE_FAILURE]
        result = compute_parse_failure_rate(codes)
        assert result.value == 1.0
        assert not result.passed

    def test_mixed(self):
        codes = [REASON_SIGNAL_PASSED, REASON_PARSE_FAILURE, REASON_SIGNAL_PASSED]
        result = compute_parse_failure_rate(codes)
        assert 0.2 < result.value < 0.5


class TestConvictionCalibration:
    def test_perfectly_calibrated(self):
        # When conviction matches accuracy, calibration error is 0
        convictions = [0.1, 0.1, 0.5, 0.5, 0.9, 0.9]
        correct = [False, False, True, False, True, True]
        metric, bins = compute_conviction_calibration(convictions, correct, n_bins=3)
        # Not perfectly 0 due to binning, but should be small
        assert metric.value < 0.5

    def test_empty_input(self):
        metric, bins = compute_conviction_calibration([], [])
        assert metric.value == 0.0


class TestMetricResult:
    def test_min_threshold_pass(self):
        m = MetricResult("test", 0.50, threshold=0.40, threshold_type="min")
        assert m.passed

    def test_min_threshold_fail(self):
        m = MetricResult("test", 0.30, threshold=0.40, threshold_type="min")
        assert not m.passed

    def test_max_threshold_pass(self):
        m = MetricResult("test", 0.03, threshold=0.05, threshold_type="max")
        assert m.passed

    def test_max_threshold_fail(self):
        m = MetricResult("test", 0.10, threshold=0.05, threshold_type="max")
        assert not m.passed


class TestEvalReport:
    def test_full_report_generation(self):
        preds = [
            {"direction": "CE", "conviction": 0.6, "horizon": "intraday", "signal_id": "a", "generated_at": "t"},
            {"direction": "PE", "conviction": 0.5, "horizon": "intraday", "signal_id": "b", "generated_at": "t"},
            {"direction": "NEUTRAL", "conviction": 0.0, "horizon": "intraday", "signal_id": "c", "generated_at": "t"},
        ]
        labels = ["CE", "CE", "NEUTRAL"]
        codes = [REASON_SIGNAL_PASSED, REASON_SIGNAL_PASSED, REASON_ADX_BELOW_THRESHOLD]
        convictions = [0.6, 0.5, 0.0]
        vix = [14.0, 15.0, 25.0]
        windows = [0, 0, 0]
        dates = [("2024-11-12", "2024-11-16")]

        report = generate_eval_report(preds, labels, codes, convictions, vix, windows, dates)
        assert report is not None
        assert report.overall_accuracy is not None
        assert len(report.window_results) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
