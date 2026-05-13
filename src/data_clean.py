"""
data_clean.py — Clean the instruction-format training data.

Fixes:
  - Rows 47-91: string conviction values mapped to floats
  - Re-serializes output JSON to ensure valid format

Run: python -m src.data_clean
"""
import json, logging
from src.config import (
    FINETUNE_INSTRUCTIONS_FILE, CLEANED_INSTRUCTIONS_FILE,
    CONVICTION_STRING_MAP,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def clean_training_data(input_path=None, output_path=None):
    """Clean the training data and write to output path.
    Returns (n_total, n_fixed, n_dropped)."""
    input_path = input_path or FINETUNE_INSTRUCTIONS_FILE
    output_path = output_path or CLEANED_INSTRUCTIONS_FILE

    lines = open(input_path, encoding="utf-8").readlines()
    cleaned = []
    n_fixed = 0
    n_dropped = 0

    for i, line in enumerate(lines):
        row = json.loads(line)
        out = json.loads(row["output"])
        modified = False

        # Fix string conviction values
        conviction = out.get("conviction")
        if isinstance(conviction, str):
            mapped = CONVICTION_STRING_MAP.get(conviction.strip().lower())
            if mapped is None:
                # Try to extract leading float from strings like "0.8 (high)"
                mapped = CONVICTION_STRING_MAP.get(conviction.strip())
            if mapped is not None:
                out["conviction"] = mapped
                n_fixed += 1
                modified = True
                logger.debug(f"Row {i}: conviction '{conviction}' -> {mapped}")
            else:
                logger.warning(f"Row {i}: cannot map conviction '{conviction}' — dropping row")
                n_dropped += 1
                continue

        # Re-serialize the output JSON to ensure it's clean
        if modified:
            row["output"] = json.dumps(out, separators=(",", ":"))

        cleaned.append(json.dumps(row, ensure_ascii=False) + "\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(cleaned)

    logger.info(f"Cleaned {len(lines)} rows -> {len(cleaned)} rows")
    logger.info(f"  Fixed: {n_fixed}, Dropped: {n_dropped}")
    logger.info(f"  Output: {output_path}")

    return len(lines), n_fixed, n_dropped


def main():
    logger.info("=" * 60)
    logger.info("DATA CLEANING — finetune_instructions.jsonl")
    logger.info("=" * 60)
    clean_training_data()


if __name__ == "__main__":
    main()
