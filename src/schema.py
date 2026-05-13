"""
schema.py — Signal schema validation and safe fallback generation.

The output schema is fixed by the brief:
    {
        "direction":    "CE" | "PE" | "NEUTRAL",
        "conviction":   float 0.0–1.0,
        "horizon":      "intraday" | "next_session",
        "signal_id":    UUID string,
        "generated_at": ISO 8601 timestamp string
    }

If the model fails to produce valid JSON, the pod must return NEUTRAL with
conviction 0.0 and log what went wrong. This module enforces that contract.
"""

import json
import uuid
import logging
from datetime import datetime, timezone, timedelta

from src.config import (
    VALID_DIRECTIONS,
    VALID_HORIZONS,
    CONVICTION_MIN,
    CONVICTION_MAX,
    SIGNAL_SCHEMA_FIELDS,
)

logger = logging.getLogger(__name__)

# IST timezone offset
IST = timezone(timedelta(hours=5, minutes=30))


def generate_signal_id() -> str:
    """Generate a unique signal ID as a UUID4 string."""
    return str(uuid.uuid4())


def generate_timestamp() -> str:
    """Generate a current IST timestamp in ISO 8601 format."""
    return datetime.now(IST).isoformat()


def validate_signal(signal: dict) -> tuple[bool, list[str]]:
    """
    Validate a signal dict against the fixed schema.

    Args:
        signal: dict to validate

    Returns:
        (is_valid, list_of_errors)
    """
    errors = []

    # Check all required fields present
    for field in SIGNAL_SCHEMA_FIELDS:
        if field not in signal:
            errors.append(f"Missing required field: {field}")

    if errors:
        return False, errors

    # Validate direction
    if signal["direction"] not in VALID_DIRECTIONS:
        errors.append(
            f"Invalid direction '{signal['direction']}'. "
            f"Must be one of {VALID_DIRECTIONS}"
        )

    # Validate conviction type and range
    conviction = signal["conviction"]
    if not isinstance(conviction, (int, float)):
        errors.append(
            f"Conviction must be a number, got {type(conviction).__name__}: "
            f"{conviction}"
        )
    else:
        if conviction < CONVICTION_MIN or conviction > CONVICTION_MAX:
            errors.append(
                f"Conviction {conviction} out of range "
                f"[{CONVICTION_MIN}, {CONVICTION_MAX}]"
            )

    # Validate horizon
    if signal["horizon"] not in VALID_HORIZONS:
        errors.append(
            f"Invalid horizon '{signal['horizon']}'. "
            f"Must be one of {VALID_HORIZONS}"
        )

    # Validate signal_id is a non-empty string
    if not isinstance(signal["signal_id"], str) or not signal["signal_id"]:
        errors.append("signal_id must be a non-empty string")

    # Validate generated_at is a non-empty string
    if not isinstance(signal["generated_at"], str) or not signal["generated_at"]:
        errors.append("generated_at must be a non-empty string")

    return len(errors) == 0, errors


def parse_model_output(raw_output: str) -> tuple[dict | None, str | None]:
    """
    Attempt to parse the raw model output as JSON and validate it.

    Args:
        raw_output: raw string from the model

    Returns:
        (parsed_signal_or_None, error_message_or_None)
    """
    # Strip whitespace and try to extract JSON
    raw_output = raw_output.strip()

    # Try to find JSON in the output (model may add extra text)
    json_start = raw_output.find("{")
    json_end = raw_output.rfind("}") + 1

    if json_start == -1 or json_end == 0:
        return None, f"No JSON object found in output: {raw_output[:200]}"

    json_str = raw_output[json_start:json_end]

    try:
        signal = json.loads(json_str)
    except json.JSONDecodeError as e:
        return None, f"JSON parse error: {e}. Raw: {json_str[:200]}"

    # Validate schema
    is_valid, errors = validate_signal(signal)
    if not is_valid:
        return None, f"Schema validation failed: {'; '.join(errors)}"

    return signal, None


def create_neutral_fallback(
    reason: str,
    raw_output: str | None = None,
    horizon: str = "intraday",
) -> dict:
    """
    Create a safe NEUTRAL fallback signal.

    This is the mandatory fallback when the model fails to produce valid JSON
    or when the orchestrator suppresses the signal.

    Args:
        reason:     reason code for the fallback
        raw_output: the raw model output that caused the fallback (for logging)
        horizon:    default horizon to use

    Returns:
        A valid signal dict with direction=NEUTRAL, conviction=0.0
    """
    signal = {
        "direction": "NEUTRAL",
        "conviction": 0.0,
        "horizon": horizon,
        "signal_id": generate_signal_id(),
        "generated_at": generate_timestamp(),
    }

    if raw_output is not None:
        logger.warning(
            "Fallback triggered | reason=%s | raw_output=%s",
            reason,
            raw_output[:500],
        )

    return signal


def signal_to_json(signal: dict) -> str:
    """Serialize a signal dict to a compact JSON string."""
    return json.dumps(signal, separators=(",", ":"))
