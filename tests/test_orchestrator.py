"""test_orchestrator.py — Tests for the orchestrator suppression rules."""
import json
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.orchestrator import Orchestrator
from src.config import (
    ADX_THRESHOLD, CONVICTION_THRESHOLD,
    REASON_ADX_BELOW_THRESHOLD, REASON_PARSE_FAILURE,
    REASON_LOW_CONVICTION, REASON_SIGNAL_PASSED,
)


def _market_state(adx=25.0, vix=15.0, pcr=1.0, spot=22000.0):
    return {
        "nifty_spot": spot, "atm_iv": 14.0, "iv_skew_25d": 1.0,
        "pcr": pcr, "adx_14": adx, "realized_vol_5d": 12.0,
        "vix_india": vix, "dte_nearest": 2, "moneyness_band": "ATM",
    }


def _valid_signal_json(direction="CE", conviction=0.65):
    return json.dumps({
        "direction": direction, "conviction": conviction,
        "horizon": "intraday", "signal_id": "test-id",
        "generated_at": "2024-10-01T09:15:00+05:30",
    })


class TestRule1_ADXSuppression:
    """Rule 1: If ADX < 20, suppress entirely and return NEUTRAL."""

    def test_adx_below_threshold_suppresses(self):
        orch = Orchestrator()
        ms = _market_state(adx=15.0)
        signal, log = orch.process(ms, raw_output=_valid_signal_json())
        assert signal["direction"] == "NEUTRAL"
        assert signal["conviction"] == 0.0
        assert log.reason_code == REASON_ADX_BELOW_THRESHOLD

    def test_adx_exactly_at_threshold_not_suppressed(self):
        orch = Orchestrator()
        ms = _market_state(adx=20.0)
        signal, log = orch.process(ms, raw_output=_valid_signal_json())
        # ADX=20 is NOT below 20, so should pass
        assert log.reason_code != REASON_ADX_BELOW_THRESHOLD

    def test_adx_just_below_threshold(self):
        orch = Orchestrator()
        ms = _market_state(adx=19.99)
        signal, log = orch.process(ms, raw_output=_valid_signal_json())
        assert log.reason_code == REASON_ADX_BELOW_THRESHOLD
        assert signal["direction"] == "NEUTRAL"

    def test_adx_zero_suppresses(self):
        orch = Orchestrator()
        ms = _market_state(adx=0.0)
        signal, log = orch.process(ms, raw_output=_valid_signal_json())
        assert log.reason_code == REASON_ADX_BELOW_THRESHOLD

    def test_adx_suppression_does_not_call_model(self):
        """When ADX < 20, the model should not be called at all."""
        orch = Orchestrator()
        ms = _market_state(adx=10.0)
        signal, log = orch.process(ms)  # No raw_output, no pod — should still work
        assert log.reason_code == REASON_ADX_BELOW_THRESHOLD
        assert log.raw_pod_output is None


class TestRule2_ParseFailure:
    """Rule 2: If model output fails to parse, return NEUTRAL."""

    def test_invalid_json_triggers_fallback(self):
        orch = Orchestrator()
        ms = _market_state(adx=25.0)
        signal, log = orch.process(ms, raw_output="not json at all")
        assert signal["direction"] == "NEUTRAL"
        assert signal["conviction"] == 0.0
        assert log.reason_code == REASON_PARSE_FAILURE

    def test_empty_output_triggers_fallback(self):
        orch = Orchestrator()
        ms = _market_state(adx=25.0)
        signal, log = orch.process(ms, raw_output="")
        assert log.reason_code == REASON_PARSE_FAILURE

    def test_partial_json_triggers_fallback(self):
        orch = Orchestrator()
        ms = _market_state(adx=25.0)
        signal, log = orch.process(ms, raw_output='{"direction": "CE"')
        assert log.reason_code == REASON_PARSE_FAILURE

    def test_wrong_schema_triggers_fallback(self):
        orch = Orchestrator()
        ms = _market_state(adx=25.0)
        raw = json.dumps({"direction": "INVALID_DIR", "conviction": 0.5,
                          "horizon": "intraday", "signal_id": "x", "generated_at": "t"})
        signal, log = orch.process(ms, raw_output=raw)
        assert log.reason_code == REASON_PARSE_FAILURE


class TestRule3_ConvictionDowngrade:
    """Rule 3: If conviction < 0.40, downgrade direction to NEUTRAL."""

    def test_low_conviction_downgrades(self):
        orch = Orchestrator()
        ms = _market_state(adx=25.0)
        raw = _valid_signal_json(direction="CE", conviction=0.35)
        signal, log = orch.process(ms, raw_output=raw)
        assert signal["direction"] == "NEUTRAL"
        assert log.reason_code == REASON_LOW_CONVICTION
        assert log.trigger_values["original_direction"] == "CE"

    def test_conviction_exactly_at_threshold_passes(self):
        orch = Orchestrator()
        ms = _market_state(adx=25.0)
        raw = _valid_signal_json(direction="PE", conviction=0.40)
        signal, log = orch.process(ms, raw_output=raw)
        assert signal["direction"] == "PE"
        assert log.reason_code == REASON_SIGNAL_PASSED

    def test_conviction_just_below_threshold(self):
        orch = Orchestrator()
        ms = _market_state(adx=25.0)
        raw = _valid_signal_json(direction="CE", conviction=0.39)
        signal, log = orch.process(ms, raw_output=raw)
        assert signal["direction"] == "NEUTRAL"
        assert log.reason_code == REASON_LOW_CONVICTION

    def test_low_conviction_neutral_stays_neutral(self):
        orch = Orchestrator()
        ms = _market_state(adx=25.0)
        raw = _valid_signal_json(direction="NEUTRAL", conviction=0.30)
        signal, log = orch.process(ms, raw_output=raw)
        assert signal["direction"] == "NEUTRAL"
        assert log.reason_code == REASON_LOW_CONVICTION


class TestSignalPassthrough:
    """Test that valid signals with sufficient conviction pass through."""

    def test_valid_ce_signal_passes(self):
        orch = Orchestrator()
        ms = _market_state(adx=28.0)
        raw = _valid_signal_json(direction="CE", conviction=0.65)
        signal, log = orch.process(ms, raw_output=raw)
        assert signal["direction"] == "CE"
        assert signal["conviction"] == 0.65
        assert log.reason_code == REASON_SIGNAL_PASSED

    def test_valid_pe_signal_passes(self):
        orch = Orchestrator()
        ms = _market_state(adx=30.0)
        raw = _valid_signal_json(direction="PE", conviction=0.80)
        signal, log = orch.process(ms, raw_output=raw)
        assert signal["direction"] == "PE"
        assert log.reason_code == REASON_SIGNAL_PASSED


class TestOrchestratorLogging:
    """Test that the orchestrator logs all decisions correctly."""

    def test_logs_accumulate(self):
        orch = Orchestrator()
        for adx in [10.0, 25.0, 25.0]:
            ms = _market_state(adx=adx)
            orch.process(ms, raw_output=_valid_signal_json())
        assert len(orch.logs) == 3

    def test_reason_codes_list(self):
        orch = Orchestrator()
        orch.process(_market_state(adx=10), raw_output=_valid_signal_json())
        orch.process(_market_state(adx=25), raw_output="bad json")
        orch.process(_market_state(adx=25), raw_output=_valid_signal_json(conviction=0.3))
        orch.process(_market_state(adx=25), raw_output=_valid_signal_json(conviction=0.6))
        codes = orch.get_reason_codes()
        assert codes == [REASON_ADX_BELOW_THRESHOLD, REASON_PARSE_FAILURE,
                         REASON_LOW_CONVICTION, REASON_SIGNAL_PASSED]

    def test_stats(self):
        orch = Orchestrator()
        orch.process(_market_state(adx=10), raw_output=_valid_signal_json())
        orch.process(_market_state(adx=25), raw_output=_valid_signal_json(conviction=0.6))
        stats = orch.get_stats()
        assert stats["total"] == 2
        assert stats["suppressed_adx"] == 1
        assert stats["passed"] == 1

    def test_reset_clears_logs(self):
        orch = Orchestrator()
        orch.process(_market_state(adx=25), raw_output=_valid_signal_json())
        orch.reset()
        assert len(orch.logs) == 0


class TestRulePrecedence:
    """Test that rules are applied in the correct order."""

    def test_adx_suppression_takes_precedence_over_parse_failure(self):
        """If ADX < 20, model is never called, so parse failure is impossible."""
        orch = Orchestrator()
        ms = _market_state(adx=15.0)
        # Even with bad output, ADX rule fires first
        signal, log = orch.process(ms, raw_output="bad json")
        assert log.reason_code == REASON_ADX_BELOW_THRESHOLD

    def test_parse_failure_before_conviction_check(self):
        """Can't check conviction if JSON doesn't parse."""
        orch = Orchestrator()
        ms = _market_state(adx=25.0)
        signal, log = orch.process(ms, raw_output="not json")
        assert log.reason_code == REASON_PARSE_FAILURE


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
