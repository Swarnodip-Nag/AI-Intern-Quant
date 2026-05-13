"""test_data_audit.py — Tests for the data audit pipeline."""
import json
import pytest
import tempfile
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_audit import audit_training_data
from src.data_clean import clean_training_data
from src.config import FINETUNE_INSTRUCTIONS_FILE, CONVICTION_STRING_MAP


class TestDataAudit:
    def test_audit_runs_on_real_data(self):
        """Audit should run on the actual training data without errors."""
        findings, summary = audit_training_data()
        assert summary["total_samples"] == 300
        assert summary["total_findings"] > 0

    def test_detects_corrupted_convictions(self):
        """Audit should detect the 45 rows with string conviction values."""
        findings, summary = audit_training_data()
        assert summary["corrupted_conviction_rows"] == 45
        # Corrupted rows are 47-91
        conviction_findings = [f for f in findings if f["field"] == "conviction" and "string" in f["issue"]]
        assert len(conviction_findings) == 45

    def test_no_label_mismatches(self):
        """Training labels should match market_states labels."""
        findings, summary = audit_training_data()
        assert summary["label_mismatches"] == 0

    def test_no_eval_leaks(self):
        """Training data should not contain samples from eval window."""
        findings, summary = audit_training_data()
        assert summary["eval_window_leaks"] == 0

    def test_direction_distribution(self):
        """Check direction distribution is reasonable."""
        findings, summary = audit_training_data()
        dist = summary["direction_distribution"]
        assert "CE" in dist and "PE" in dist and "NEUTRAL" in dist
        assert all(v > 0 for v in dist.values())


class TestDataCleaning:
    def test_cleaning_fixes_corrupted_rows(self):
        """Cleaning should fix the 45 corrupted conviction rows."""
        n_total, n_fixed, n_dropped = clean_training_data()
        assert n_total == 300
        assert n_fixed == 45
        assert n_dropped == 0

    def test_cleaned_output_has_valid_convictions(self):
        """All convictions in cleaned data should be floats."""
        from src.config import CLEANED_INSTRUCTIONS_FILE
        clean_training_data()  # Ensure cleaned file exists
        with open(CLEANED_INSTRUCTIONS_FILE, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                out = json.loads(row["output"])
                c = out["conviction"]
                assert isinstance(c, (int, float)), f"Row {i}: conviction is {type(c)}: {c}"
                assert 0.0 <= c <= 1.0, f"Row {i}: conviction out of range: {c}"

    def test_cleaned_preserves_good_rows(self):
        """Rows without issues should be unchanged."""
        from src.config import CLEANED_INSTRUCTIONS_FILE
        clean_training_data()
        original = open(FINETUNE_INSTRUCTIONS_FILE, encoding="utf-8").readlines()
        cleaned = open(CLEANED_INSTRUCTIONS_FILE, encoding="utf-8").readlines()
        # Row 0 should be unchanged
        orig_row = json.loads(original[0])
        clean_row = json.loads(cleaned[0])
        assert orig_row["input"] == clean_row["input"]
        assert json.loads(orig_row["output"])["direction"] == json.loads(clean_row["output"])["direction"]


class TestConvictionMapping:
    def test_all_mappings_are_valid_floats(self):
        for key, val in CONVICTION_STRING_MAP.items():
            assert isinstance(val, float)
            assert 0.0 <= val <= 1.0

    def test_known_corrupted_values_have_mappings(self):
        known_corrupted = ["high", "moderate", "low", "strong", "weak",
                           "high confidence", "moderate confidence", "0.8 (high)"]
        for val in known_corrupted:
            assert val in CONVICTION_STRING_MAP, f"No mapping for '{val}'"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
