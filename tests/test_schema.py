"""test_schema.py — Tests for signal schema validation and fallback generation."""
import json
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.schema import validate_signal, parse_model_output, create_neutral_fallback, generate_signal_id


class TestValidateSignal:
    def _valid_signal(self):
        return {
            "direction": "CE",
            "conviction": 0.65,
            "horizon": "intraday",
            "signal_id": "abc-123",
            "generated_at": "2024-10-15T09:15:00+05:30",
        }

    def test_valid_signal_passes(self):
        is_valid, errors = validate_signal(self._valid_signal())
        assert is_valid
        assert errors == []

    def test_valid_directions(self):
        for d in ["CE", "PE", "NEUTRAL"]:
            sig = self._valid_signal()
            sig["direction"] = d
            is_valid, _ = validate_signal(sig)
            assert is_valid, f"Direction '{d}' should be valid"

    def test_invalid_direction(self):
        sig = self._valid_signal()
        sig["direction"] = "CALL"
        is_valid, errors = validate_signal(sig)
        assert not is_valid
        assert any("direction" in e.lower() for e in errors)

    def test_conviction_boundary_low(self):
        sig = self._valid_signal()
        sig["conviction"] = 0.0
        is_valid, _ = validate_signal(sig)
        assert is_valid

    def test_conviction_boundary_high(self):
        sig = self._valid_signal()
        sig["conviction"] = 1.0
        is_valid, _ = validate_signal(sig)
        assert is_valid

    def test_conviction_out_of_range_negative(self):
        sig = self._valid_signal()
        sig["conviction"] = -0.1
        is_valid, _ = validate_signal(sig)
        assert not is_valid

    def test_conviction_out_of_range_above_one(self):
        sig = self._valid_signal()
        sig["conviction"] = 1.1
        is_valid, _ = validate_signal(sig)
        assert not is_valid

    def test_conviction_string_type_fails(self):
        sig = self._valid_signal()
        sig["conviction"] = "high"
        is_valid, errors = validate_signal(sig)
        assert not is_valid
        assert any("number" in e.lower() or "conviction" in e.lower() for e in errors)

    def test_missing_field(self):
        sig = self._valid_signal()
        del sig["signal_id"]
        is_valid, errors = validate_signal(sig)
        assert not is_valid
        assert any("signal_id" in e for e in errors)

    def test_invalid_horizon(self):
        sig = self._valid_signal()
        sig["horizon"] = "weekly"
        is_valid, _ = validate_signal(sig)
        assert not is_valid


class TestParseModelOutput:
    def test_valid_json(self):
        raw = json.dumps({
            "direction": "PE", "conviction": 0.55, "horizon": "intraday",
            "signal_id": "x-1", "generated_at": "2024-10-01T09:15:00+05:30",
        })
        signal, error = parse_model_output(raw)
        assert signal is not None
        assert error is None
        assert signal["direction"] == "PE"

    def test_json_with_surrounding_text(self):
        raw = 'Here is the signal: {"direction": "CE", "conviction": 0.7, "horizon": "intraday", "signal_id": "x", "generated_at": "t"} done.'
        signal, error = parse_model_output(raw)
        assert signal is not None

    def test_invalid_json(self):
        signal, error = parse_model_output("this is not json")
        assert signal is None
        assert error is not None

    def test_empty_string(self):
        signal, error = parse_model_output("")
        assert signal is None

    def test_valid_json_invalid_schema(self):
        raw = json.dumps({"direction": "INVALID", "conviction": 0.5, "horizon": "intraday", "signal_id": "x", "generated_at": "t"})
        signal, error = parse_model_output(raw)
        assert signal is None
        assert "direction" in error.lower() or "validation" in error.lower()


class TestNeutralFallback:
    def test_fallback_is_neutral(self):
        fb = create_neutral_fallback("TEST_REASON")
        assert fb["direction"] == "NEUTRAL"
        assert fb["conviction"] == 0.0

    def test_fallback_has_all_fields(self):
        fb = create_neutral_fallback("TEST")
        is_valid, errors = validate_signal(fb)
        assert is_valid, f"Fallback should be valid: {errors}"

    def test_signal_id_is_unique(self):
        ids = {generate_signal_id() for _ in range(100)}
        assert len(ids) == 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
