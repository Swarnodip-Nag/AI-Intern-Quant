"""
orchestrator.py — Signal orchestrator wrapper for the NIFTY 50 pod.

The orchestrator wraps the pod and applies three rules in sequence:
  1. If ADX < 20 → suppress entirely, return NEUTRAL without calling model
  2. If model output fails to parse → return NEUTRAL, log raw output
  3. If conviction < 0.40 → downgrade direction to NEUTRAL

Every decision is logged with a reason code and the values that triggered it.
The downstream pipeline only ever reads orchestrator output.
"""
import json, logging, time
from datetime import datetime
from src.config import (
    ADX_THRESHOLD, CONVICTION_THRESHOLD,
    REASON_ADX_BELOW_THRESHOLD, REASON_PARSE_FAILURE,
    REASON_LOW_CONVICTION, REASON_SIGNAL_PASSED,
)
from src.schema import (
    create_neutral_fallback, parse_model_output,
    validate_signal, generate_signal_id, generate_timestamp,
)

logger = logging.getLogger(__name__)


class OrchestratorLog:
    """Structured log entry for every orchestrator decision."""
    def __init__(self, timestamp, market_state, reason_code, trigger_values,
                 raw_pod_output, final_signal):
        self.timestamp = timestamp
        self.market_state = market_state
        self.reason_code = reason_code
        self.trigger_values = trigger_values
        self.raw_pod_output = raw_pod_output
        self.final_signal = final_signal

    def to_dict(self):
        return {
            "timestamp": self.timestamp,
            "reason_code": self.reason_code,
            "trigger_values": self.trigger_values,
            "raw_pod_output": self.raw_pod_output,
            "final_signal": self.final_signal,
        }

    def __repr__(self):
        return (f"OrchestratorLog(reason={self.reason_code}, "
                f"triggers={self.trigger_values}, "
                f"direction={self.final_signal.get('direction')}, "
                f"conviction={self.final_signal.get('conviction')})")


class Orchestrator:
    """
    Signal orchestrator that wraps a pod and applies suppression rules.

    Usage:
        pod = SignalPod(...)
        orch = Orchestrator(pod)
        signal, log = orch.process(market_state)
    """

    def __init__(self, pod=None):
        """
        Args:
            pod: a callable or object with .generate(market_state) -> str
                 If None, orchestrator runs in validation-only mode.
        """
        self.pod = pod
        self.logs = []

    def process(self, market_state: dict, raw_output: str = None) -> tuple[dict, OrchestratorLog]:
        """
        Process a market state through the orchestrator rules.

        Args:
            market_state: dict with market features (must include adx_14)
            raw_output:   if provided, skip pod inference and use this output
                          (useful for evaluation without a live model)

        Returns:
            (final_signal_dict, orchestrator_log)
        """
        ts = datetime.now().isoformat()
        adx = market_state.get("adx_14", 0.0)

        # ─── Rule 1: ADX < 20 → suppress entirely ─────────────
        if adx < ADX_THRESHOLD:
            signal = create_neutral_fallback(
                reason=REASON_ADX_BELOW_THRESHOLD,
                horizon="intraday",
            )
            log = OrchestratorLog(
                timestamp=ts,
                market_state=market_state,
                reason_code=REASON_ADX_BELOW_THRESHOLD,
                trigger_values={"adx_14": adx, "threshold": ADX_THRESHOLD},
                raw_pod_output=None,
                final_signal=signal,
            )
            self.logs.append(log)
            logger.info("SUPPRESSED | ADX=%.2f < %.2f | %s", adx, ADX_THRESHOLD, REASON_ADX_BELOW_THRESHOLD)
            return signal, log

        # ─── Call the pod (or use provided raw output) ─────────
        if raw_output is None:
            if self.pod is None:
                raise ValueError("No pod configured and no raw_output provided")
            raw_output = self.pod.generate(market_state)

        # ─── Rule 2: Parse failure → NEUTRAL fallback ──────────
        parsed_signal, parse_error = parse_model_output(raw_output)
        if parsed_signal is None:
            signal = create_neutral_fallback(
                reason=REASON_PARSE_FAILURE,
                raw_output=raw_output,
                horizon="intraday",
            )
            log = OrchestratorLog(
                timestamp=ts,
                market_state=market_state,
                reason_code=REASON_PARSE_FAILURE,
                trigger_values={"parse_error": parse_error},
                raw_pod_output=raw_output,
                final_signal=signal,
            )
            self.logs.append(log)
            logger.warning("PARSE_FAILURE | error=%s | raw=%s", parse_error, raw_output[:200])
            return signal, log

        # ─── Rule 3: Conviction < 0.40 → downgrade ────────────
        conviction = parsed_signal.get("conviction", 0.0)
        if conviction < CONVICTION_THRESHOLD:
            # Keep conviction value but change direction to NEUTRAL
            downgraded = parsed_signal.copy()
            downgraded["direction"] = "NEUTRAL"
            log = OrchestratorLog(
                timestamp=ts,
                market_state=market_state,
                reason_code=REASON_LOW_CONVICTION,
                trigger_values={
                    "conviction": conviction,
                    "threshold": CONVICTION_THRESHOLD,
                    "original_direction": parsed_signal["direction"],
                },
                raw_pod_output=raw_output,
                final_signal=downgraded,
            )
            self.logs.append(log)
            logger.info(
                "DOWNGRADED | conviction=%.3f < %.2f | %s -> NEUTRAL",
                conviction, CONVICTION_THRESHOLD, parsed_signal["direction"]
            )
            return downgraded, log

        # ─── Signal passes all rules ───────────────────────────
        log = OrchestratorLog(
            timestamp=ts,
            market_state=market_state,
            reason_code=REASON_SIGNAL_PASSED,
            trigger_values={
                "adx_14": adx,
                "conviction": conviction,
                "direction": parsed_signal["direction"],
            },
            raw_pod_output=raw_output,
            final_signal=parsed_signal,
        )
        self.logs.append(log)
        logger.info(
            "PASSED | direction=%s conviction=%.3f adx=%.2f",
            parsed_signal["direction"], conviction, adx
        )
        return parsed_signal, log

    def get_logs(self) -> list[dict]:
        """Return all decision logs as a list of dicts."""
        return [log.to_dict() for log in self.logs]

    def get_reason_codes(self) -> list[str]:
        """Return all reason codes in order."""
        return [log.reason_code for log in self.logs]

    def get_stats(self) -> dict:
        """Compute summary statistics of orchestrator decisions."""
        codes = self.get_reason_codes()
        n = len(codes)
        if n == 0:
            return {"total": 0}
        return {
            "total": n,
            "passed": sum(1 for c in codes if c == REASON_SIGNAL_PASSED),
            "suppressed_adx": sum(1 for c in codes if c == REASON_ADX_BELOW_THRESHOLD),
            "parse_failures": sum(1 for c in codes if c == REASON_PARSE_FAILURE),
            "downgraded": sum(1 for c in codes if c == REASON_LOW_CONVICTION),
            "pass_rate": sum(1 for c in codes if c == REASON_SIGNAL_PASSED) / n,
            "suppression_rate": sum(1 for c in codes if c == REASON_ADX_BELOW_THRESHOLD) / n,
            "parse_failure_rate": sum(1 for c in codes if c == REASON_PARSE_FAILURE) / n,
            "downgrade_rate": sum(1 for c in codes if c == REASON_LOW_CONVICTION) / n,
        }

    def reset(self):
        """Clear all logs."""
        self.logs = []
