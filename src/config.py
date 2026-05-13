"""
config.py — Central configuration for the NIFTY 50 signal pod.

All constants, thresholds, schema definitions, and paths are defined here.
No magic numbers elsewhere in the codebase.
"""

from pathlib import Path
import os

# ──────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "slm_intern_data"
CACHE_DIR = PROJECT_ROOT / "cache"
MLRUNS_DIR = CACHE_DIR / "mlruns"
CLEANED_DATA_DIR = CACHE_DIR / "cleaned_data"
EVAL_RESULTS_DIR = CACHE_DIR / "eval_results"
MODEL_CACHE_DIR = CACHE_DIR / "models"

# Create cache directories on import
for d in [CACHE_DIR, MLRUNS_DIR, CLEANED_DATA_DIR, EVAL_RESULTS_DIR, MODEL_CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Data files
MARKET_STATES_FILE = DATA_DIR / "market_states.parquet"
FINETUNE_INSTRUCTIONS_FILE = DATA_DIR / "finetune_instructions.jsonl"
RAG_CORPUS_FILE = DATA_DIR / "rag_corpus.jsonl"
CLEANED_INSTRUCTIONS_FILE = CLEANED_DATA_DIR / "finetune_instructions_cleaned.jsonl"

# ──────────────────────────────────────────────────────────────
# Signal schema: fixed by the brief — do NOT modify
# ──────────────────────────────────────────────────────────────
VALID_DIRECTIONS = {"CE", "PE", "NEUTRAL"}
VALID_HORIZONS = {"intraday", "next_session"}
CONVICTION_MIN = 0.0
CONVICTION_MAX = 1.0

SIGNAL_SCHEMA_FIELDS = {
    "direction":    str,   # CE | PE | NEUTRAL
    "conviction":   float, # 0.0 – 1.0
    "horizon":      str,   # intraday | next_session
    "signal_id":    str,   # UUID
    "generated_at": str,   # ISO 8601 timestamp with IST offset
}

# ──────────────────────────────────────────────────────────────
# Orchestrator thresholds: fixed by the brief — do NOT modify
# ──────────────────────────────────────────────────────────────
ADX_THRESHOLD = 20.0          # Below this → suppress entirely
CONVICTION_THRESHOLD = 0.40   # Below this → downgrade to NEUTRAL

# ──────────────────────────────────────────────────────────────
# Orchestrator reason codes
# ──────────────────────────────────────────────────────────────
REASON_ADX_BELOW_THRESHOLD = "ADX_BELOW_THRESHOLD"
REASON_PARSE_FAILURE = "PARSE_FAILURE"
REASON_LOW_CONVICTION = "LOW_CONVICTION"
REASON_SIGNAL_PASSED = "SIGNAL_PASSED"

# ──────────────────────────────────────────────────────────────
# Eval suite thresholds — committed BEFORE training
# These are specific values, not placeholders.
# ──────────────────────────────────────────────────────────────
EVAL_THRESHOLDS = {
    # Directional accuracy per 5-day window (walk-forward)
    "directional_accuracy_min": 0.40,

    # Schema validity: fraction of outputs that parse as valid JSON
    "schema_pass_rate_min": 0.95,

    # Parse failure rate must be below this
    "parse_failure_rate_max": 0.05,

    # Conviction calibration: mean absolute calibration error
    "conviction_calibration_max_error": 0.20,

    # Orchestrator suppression rate (expected range, not a hard pass/fail)
    "suppression_rate_expected_low": 0.05,
    "suppression_rate_expected_high": 0.40,

    # Low-conviction downgrade rate
    "downgrade_rate_expected_low": 0.10,
    "downgrade_rate_expected_high": 0.50,
}

# ──────────────────────────────────────────────────────────────
# VIX regime thresholds for sliced evaluation
# ──────────────────────────────────────────────────────────────
VIX_HIGH_THRESHOLD = 20.0   # VIX above this = high-vol regime
VIX_LOW_THRESHOLD = 20.0    # VIX at or below this = low-vol regime

# ──────────────────────────────────────────────────────────────
# Walk-forward evaluation configuration
# ──────────────────────────────────────────────────────────────
TRAINING_DAYS = 30           # Days 1–30
EVAL_DAYS = 30               # Days 31–60
EVAL_WINDOW_SIZE = 5         # 5-day rolling windows
BOOTSTRAP_SAMPLES = 1000     # For confidence intervals

# ──────────────────────────────────────────────────────────────
# Market state input features
# ──────────────────────────────────────────────────────────────
MARKET_STATE_FEATURES = [
    "nifty_spot",
    "atm_iv",
    "iv_skew_25d",
    "pcr",
    "adx_14",
    "realized_vol_5d",
    "vix_india",
    "dte_nearest",
    "moneyness_band",
]

# ──────────────────────────────────────────────────────────────
# Model configuration
# ──────────────────────────────────────────────────────────────
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MODEL_CHOICE_JUSTIFICATION = (
    "TinyLlama-1.1B chosen over Phi-2 (2.7B) because: "
    "(1) fits comfortably on Kaggle T4 with LoRA, "
    "(2) 4-bit quantized inference is fast on CPU, "
    "(3) smaller model = faster iteration with limited Kaggle hours, "
    "(4) structured JSON output doesn't require the larger reasoning "
    "capacity of Phi-2."
)

# LoRA configuration — each parameter justified
LORA_CONFIG = {
    "r": 8,               # Rank 8: sweet spot between expressiveness and
                           # overfitting on 255 cleaned samples
    "lora_alpha": 16,      # Alpha = 2*r is standard; controls update magnitude
    "lora_dropout": 0.05,  # Light dropout: dataset is small but structured
    "target_modules": ["q_proj", "v_proj"],  # Attention projections only;
                           # k_proj omitted to reduce params on small dataset
    "bias": "none",
    "task_type": "CAUSAL_LM",
}

# Training hyperparameters
TRAINING_CONFIG = {
    "num_train_epochs": 5,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "warmup_ratio": 0.05,
    "weight_decay": 0.01,
    "max_seq_length": 512,
    "logging_steps": 10,
    "save_strategy": "epoch",
    "fp16": True,
}

# ──────────────────────────────────────────────────────────────
# Data cleaning: conviction string → float mapping
# ──────────────────────────────────────────────────────────────
CONVICTION_STRING_MAP = {
    "0.8 (high)":          0.80,
    "high":                0.75,
    "moderate":            0.50,
    "low":                 0.25,
    "high confidence":     0.75,
    "moderate confidence": 0.50,
    "strong":              0.80,
    "weak":                0.20,
}

# ──────────────────────────────────────────────────────────────
# Instruction template for the signal pod
# ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a trading signal generator for NIFTY 50 options. "
    "Analyze the provided market state snapshot and generate a "
    "structured trading signal. Return ONLY valid JSON matching "
    "the required schema. Schema: "
    '{\"direction\": \"CE\"|\"PE\"|\"NEUTRAL\", '
    '\"conviction\": float 0.0-1.0, '
    '\"horizon\": \"intraday\"|\"next_session\", '
    '\"signal_id\": string, '
    '\"generated_at\": string}'
)

RAG_CONTEXT_TEMPLATE = (
    "The following are {k} similar historical market episodes for context:\n"
    "{episodes}\n\n"
    "Now analyze the current market state and generate a signal."
)

INSTRUCTION_TEMPLATE_NO_RAG = (
    "<|system|>\n{system_prompt}</s>\n"
    "<|user|>\n{market_state_json}</s>\n"
    "<|assistant|>\n"
)

INSTRUCTION_TEMPLATE_WITH_RAG = (
    "<|system|>\n{system_prompt}</s>\n"
    "<|user|>\n{rag_context}\n\nCurrent market state:\n{market_state_json}</s>\n"
    "<|assistant|>\n"
)

# MLflow configuration
MLFLOW_TRACKING_URI = str(MLRUNS_DIR)
MLFLOW_EXPERIMENT_NAME = "nifty-signal-pod"
