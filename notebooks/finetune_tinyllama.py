# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # TinyLlama-1.1B Fine-Tuning — NIFTY 50 Signal Pod
#
# Fine-tuning TinyLlama-1.1B-Chat with LoRA on cleaned NIFTY 50 instruction data.
#
# **Key decisions:**
# - Base model: TinyLlama-1.1B-Chat-v1.0 (fits T4 easily with LoRA)
# - LoRA: rank=8, alpha=16, target_modules=['q_proj','v_proj']
# - Training on cleaned instruction data (45 corrupted rows fixed)
# - MLflow tracking from run 1
# - 4-bit quantized inference export
#
# **Environment:** Kaggle free-tier GPU (T4, 16 GB VRAM)

# %% [markdown]
# ## Cell 1: Install Dependencies
# Pin all versions to prevent conflicts on Kaggle.

# %%
import subprocess, sys

def install(packages):
    """Install packages quietly, suppressing pip output."""
    for pkg in packages:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", pkg],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

install([
    "transformers==4.44.2",
    "peft==0.12.0",
    "trl==0.9.6",
    "bitsandbytes==0.43.3",
    "accelerate==0.34.2",
    "datasets==2.21.0",
    "mlflow==2.16.2",
    "sentencepiece",
    "protobuf",
    "huggingface_hub",
])
print("All dependencies installed successfully.")

# %% [markdown]
# ## Cell 2: Imports & GPU Check

# %%
import json
import os
import torch
import mlflow
import numpy as np
from pathlib import Path
from datetime import datetime
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# GPU diagnostics
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
else:
    raise RuntimeError("No GPU detected — this notebook requires a Kaggle T4 GPU.")

# %% [markdown]
# ## Cell 3: Configuration
#
# All hyperparameters in one place, justified individually.
# These match `src/config.py` exactly.

# %%
# Model
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
OUTPUT_DIR = "./tinyllama-nifty-signal-pod"

# MLflow
MLFLOW_TRACKING_URI = "./mlruns"

# LoRA configuration — each parameter justified:
#   r=8:      Rank 8 is the sweet spot for ~300 structured training samples;
#             rank 4 under-fits, rank 16 risks over-fitting.
#   alpha=16: Standard 2× rank scaling controls effective learning rate.
#   dropout=0.05: Light regularisation; dataset is small but highly structured.
#   target_modules: q_proj + v_proj only; k_proj omitted to limit trainable
#                   parameters on a small dataset.
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "v_proj"]

# Training hyperparameters
NUM_EPOCHS = 5
BATCH_SIZE = 4
GRAD_ACCUM = 4            # Effective batch size = 16
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 512
WARMUP_RATIO = 0.05

# HuggingFace Hub (for LoRA weight upload)
HF_REPO_ID = "YOUR_USERNAME/nifty-signal-pod-lora"  # <-- REPLACE with your repo
HF_PRIVATE = True

# System prompt — matches src/config.py SYSTEM_PROMPT
SYSTEM_PROMPT = (
    "You are a trading signal generator for NIFTY 50 options. "
    "Analyze the provided market state snapshot and generate a "
    "structured trading signal. Return ONLY valid JSON matching "
    "the required schema. Schema: "
    '{"direction": "CE"|"PE"|"NEUTRAL", '
    '"conviction": float 0.0-1.0, '
    '"horizon": "intraday"|"next_session", '
    '"signal_id": string, '
    '"generated_at": string}'
)

print("Configuration loaded.")

# %% [markdown]
# ## Cell 4: Setup MLflow
#
# Tracking is initialised **before** any training begins.
# Every experiment is logged from run one.

# %%
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("nifty-signal-pod")

print(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")
print(f"Experiment: nifty-signal-pod")
print(f"Timestamp: {datetime.now().isoformat()}")

# %% [markdown]
# ## Cell 5: Load and Prepare Data
#
# Training data has been cleaned: 45 corrupted conviction fields (string values
# like "high", "moderate") were mapped to calibrated floats using a deterministic
# mapping before training. See `src/data_audit.py` and `src/data_clean.py`.
#
# **Prompt format**: Uses TinyLlama chat template (<|system|>, <|user|>, <|assistant|>)
# matching what `src/pod.py` uses at inference time.

# %%
# Primary path: Kaggle dataset upload
DATA_PATH = "/kaggle/input/nifty-signal-data/finetune_instructions_cleaned.jsonl"

# Fallback paths for local testing
if not os.path.exists(DATA_PATH):
    DATA_PATH = "./cache/cleaned_data/finetune_instructions_cleaned.jsonl"
if not os.path.exists(DATA_PATH):
    DATA_PATH = "../cache/cleaned_data/finetune_instructions_cleaned.jsonl"

assert os.path.exists(DATA_PATH), f"Data file not found at any expected path. Upload cleaned JSONL to Kaggle dataset."

with open(DATA_PATH, "r", encoding="utf-8") as f:
    raw_data = [json.loads(line) for line in f if line.strip()]

print(f"Loaded {len(raw_data)} training samples from: {DATA_PATH}")


def format_sample(sample):
    """
    Format a single training sample into the TinyLlama chat template.

    Template (matches src/config.py INSTRUCTION_TEMPLATE_NO_RAG):
        <|system|>\n{instruction}</s>\n
        <|user|>\n{input}</s>\n
        <|assistant|>\n{output}</s>

    This is the SAME template used at inference time in pod.py,
    ensuring no train/inference prompt mismatch.
    """
    prompt = (
        f"<|system|>\n{sample['instruction']}</s>\n"
        f"<|user|>\n{sample['input']}</s>\n"
        f"<|assistant|>\n{sample['output']}</s>"
    )
    return {"text": prompt}


formatted = [format_sample(s) for s in raw_data]
dataset = Dataset.from_list(formatted)

print(f"Dataset size: {len(dataset)} samples")
print(f"\n--- Sample prompt (first 500 chars) ---\n{formatted[0]['text'][:500]}")

# %% [markdown]
# ## Cell 6: Load Model with 4-Bit Quantization
#
# Using NF4 quantization with double quantization for memory efficiency.
# The T4 (16 GB VRAM) comfortably fits TinyLlama-1.1B in 4-bit.

# %%
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)

print(f"Model loaded: {BASE_MODEL}")
print(f"Model parameters: {model.num_parameters():,}")
print(f"Device: {model.device}")

# %% [markdown]
# ## Cell 7: Apply LoRA
#
# LoRA adapters target attention projections only. This keeps trainable parameters
# well under 1% of total, which is appropriate for a small, structured dataset.

# %%
lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=TARGET_MODULES,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
trainable, total = model.get_nb_trainable_parameters()

print(f"LoRA config: r={LORA_R}, alpha={LORA_ALPHA}, dropout={LORA_DROPOUT}")
print(f"Target modules: {TARGET_MODULES}")
print(f"Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

# %% [markdown]
# ## Cell 8: Manual Tokenization
#
# We manually tokenize and mask labels so only the assistant's response
# contributes to the loss. This prevents the loss collapse issue that occurs
# when TRL's SFTTrainer auto-masks incorrectly.

# %%
def tokenize_and_mask(sample, max_length=MAX_SEQ_LENGTH):
    """
    Tokenize a sample and create labels where only the assistant response
    tokens contribute to loss (prompt tokens are masked with -100).
    """
    text = sample["text"]

    # Find the split point: everything after "<|assistant|>\n" is the target
    marker = "<|assistant|>\n"
    marker_pos = text.find(marker)
    if marker_pos < 0:
        # Fallback: train on entire sequence
        prompt_text = ""
        full_text = text
    else:
        prompt_text = text[:marker_pos + len(marker)]
        full_text = text

    # Tokenize
    full_enc = tokenizer(
        full_text,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors=None,
    )

    prompt_enc = tokenizer(
        prompt_text,
        truncation=True,
        max_length=max_length,
        return_tensors=None,
    )

    # Create labels: mask prompt tokens with -100
    labels = full_enc["input_ids"].copy()
    prompt_len = len(prompt_enc["input_ids"])
    for i in range(min(prompt_len, len(labels))):
        labels[i] = -100

    # Also mask padding tokens
    for i in range(len(labels)):
        if full_enc["attention_mask"][i] == 0:
            labels[i] = -100

    return {
        "input_ids": full_enc["input_ids"],
        "attention_mask": full_enc["attention_mask"],
        "labels": labels,
    }

tokenized = dataset.map(
    tokenize_and_mask,
    remove_columns=["text"],
    desc="Tokenizing",
)

# Verify masking
sample_labels = tokenized[0]["labels"]
n_masked = sum(1 for x in sample_labels if x == -100)
n_active = sum(1 for x in sample_labels if x != -100)
print(f"Sample 0: {n_masked} masked tokens, {n_active} active (trainable) tokens")
print(f"Dataset tokenized: {len(tokenized)} samples")

# %% [markdown]
# ## Cell 9: Training
#
# - Optimiser: paged_adamw_32bit (memory-efficient for 4-bit training)
# - LR schedule: cosine decay with 5% warmup
# - FP16 mixed precision on T4
# - MLflow logs every metric from run one

# %%
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    warmup_ratio=WARMUP_RATIO,
    weight_decay=0.01,
    logging_steps=5,
    save_strategy="epoch",
    fp16=True,
    report_to="mlflow",
    optim="paged_adamw_32bit",
    lr_scheduler_type="cosine",
    max_grad_norm=0.3,
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    train_dataset=tokenized,
    tokenizer=tokenizer,
    args=training_args,
)

# Start MLflow run — all logging happens inside this context
with mlflow.start_run(run_name=f"tinyllama-lora-r{LORA_R}-e{NUM_EPOCHS}") as run:
    # Log all configuration as parameters
    mlflow.log_params({
        "base_model": BASE_MODEL,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "target_modules": str(TARGET_MODULES),
        "num_epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "effective_batch_size": BATCH_SIZE * GRAD_ACCUM,
        "learning_rate": LEARNING_RATE,
        "max_seq_length": MAX_SEQ_LENGTH,
        "n_train_samples": len(tokenized),
        "n_corrupted_fixed": 45,
        "warmup_ratio": WARMUP_RATIO,
        "weight_decay": 0.01,
        "optimizer": "paged_adamw_32bit",
        "lr_scheduler": "cosine",
        "quantization": "NF4_double_quant",
        "prompt_format": "tinyllama_chat",
        "label_masking": "manual_prompt_masking",
    })

    print(f"\n{'='*60}")
    print(f"Starting training at {datetime.now().isoformat()}")
    print(f"Config: epochs={NUM_EPOCHS}, batch={BATCH_SIZE}x{GRAD_ACCUM}, lr={LEARNING_RATE}")
    print(f"MLflow run ID: {run.info.run_id}")
    print(f"{'='*60}\n")

    train_result = trainer.train()

    # Log final training metrics
    metrics = train_result.metrics
    mlflow.log_metrics({
        "final_train_loss": train_result.training_loss,
        "train_runtime_seconds": metrics.get("train_runtime", 0),
        "train_samples_per_second": metrics.get("train_samples_per_second", 0),
        "train_steps_per_second": metrics.get("train_steps_per_second", 0),
        "total_flos": float(metrics.get("total_flos", 0)),
    })

    # Save adapter weights inside MLflow context
    ADAPTER_DIR = f"{OUTPUT_DIR}/adapter"
    model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)

    # Log adapter as MLflow artifact
    mlflow.log_artifacts(ADAPTER_DIR, artifact_path="lora_adapter")

    print(f"\n{'='*60}")
    print(f"Training complete at {datetime.now().isoformat()}")
    print(f"Final train loss: {train_result.training_loss:.4f}")
    print(f"Runtime: {metrics.get('train_runtime', 0):.1f}s")
    print(f"Adapter saved to: {ADAPTER_DIR}")
    print(f"Adapter logged to MLflow run: {run.info.run_id}")
    print(f"{'='*60}")

# %% [markdown]
# ## Cell 10: Upload LoRA Adapter to HuggingFace Hub
#
# Upload the trained LoRA adapter weights to a private HuggingFace repository.
# This provides a persistent download link for the submission.

# %%
from huggingface_hub import HfApi, login

# Authenticate — set your HF token as a Kaggle secret named "HF_TOKEN"
# or paste it directly (not recommended for public notebooks)
HF_TOKEN = os.environ.get("HF_TOKEN", None)

if HF_TOKEN:
    login(token=HF_TOKEN)
    api = HfApi()

    # Create repo if it doesn't exist
    try:
        api.create_repo(
            repo_id=HF_REPO_ID,
            private=HF_PRIVATE,
            exist_ok=True,
        )
        print(f"Repository ready: https://huggingface.co/{HF_REPO_ID}")
    except Exception as e:
        print(f"Repo creation note: {e}")

    # Upload adapter directory
    api.upload_folder(
        folder_path=ADAPTER_DIR,
        repo_id=HF_REPO_ID,
        commit_message=f"LoRA adapter: r={LORA_R}, alpha={LORA_ALPHA}, epochs={NUM_EPOCHS}, loss={train_result.training_loss:.4f}",
    )
    print(f"Adapter uploaded to: https://huggingface.co/{HF_REPO_ID}")
else:
    print("HF_TOKEN not set — skipping Hub upload.")
    print(f"To upload manually, run:")
    print(f"  huggingface-cli upload {HF_REPO_ID} {ADAPTER_DIR} --private")

# %% [markdown]
# ## Cell 11: Inference Test
#
# Quick sanity check: generate a signal from a sample market state and validate
# the JSON output schema.

# %%
test_market_state = {
    "nifty_spot": 22000.0,
    "atm_iv": 14.5,
    "iv_skew_25d": 1.5,
    "pcr": 1.05,
    "adx_14": 28.0,
    "realized_vol_5d": 12.0,
    "vix_india": 15.0,
    "dte_nearest": 2,
    "moneyness_band": "ATM",
}

prompt = (
    f"<|system|>\n{SYSTEM_PROMPT}</s>\n"
    f"<|user|>\n{json.dumps(test_market_state)}</s>\n"
    f"<|assistant|>\n"
)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        temperature=0.3,
        do_sample=True,
        top_p=0.9,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id,
    )

generated = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True,
)
print(f"\nTest inference output:\n{generated}")

# Validate output schema
try:
    # Extract JSON from output (model may add surrounding text)
    raw = generated.strip()
    json_start = raw.find("{")
    json_end = raw.rfind("}") + 1
    if json_start >= 0 and json_end > json_start:
        signal = json.loads(raw[json_start:json_end])
        required_fields = {"direction", "conviction", "horizon", "signal_id", "generated_at"}
        missing = required_fields - set(signal.keys())
        if missing:
            print(f"\nSchema validation: PARTIAL — missing fields: {missing}")
        else:
            print(f"\nParsed signal: {json.dumps(signal, indent=2)}")
            print("Schema validation: PASS ✓")
    else:
        print("\nSchema validation: FAIL — no JSON object found in output")
except json.JSONDecodeError as e:
    print(f"\nJSON parse error: {e}")
    print("Schema validation: FAIL — needs more training or prompt tuning")

# %% [markdown]
# ## Cell 12: Download MLflow Artifacts (for repo)
#
# Package mlruns for download so they can be placed in the repo.

# %%
import shutil

# Create archive of mlruns
if os.path.exists("./mlruns"):
    shutil.make_archive("mlruns_export", "zip", ".", "mlruns")
    print("MLflow artifacts archived to: mlruns_export.zip")
    print("Download this file and extract to cache/mlruns/ in your repo.")
else:
    print("No mlruns directory found.")

# Also archive the adapter
if os.path.exists(ADAPTER_DIR):
    shutil.make_archive("lora_adapter_export", "zip", ".", ADAPTER_DIR)
    print(f"LoRA adapter archived to: lora_adapter_export.zip")
    print("Download this file and extract to cache/models/adapter/ in your repo.")

# %% [markdown]
# ## Summary
#
# | Item | Value |
# |------|-------|
# | Base model | TinyLlama-1.1B-Chat-v1.0 |
# | LoRA rank | 8 |
# | LoRA alpha | 16 |
# | Target modules | q_proj, v_proj |
# | Prompt format | TinyLlama chat (<\|system\|>, <\|user\|>, <\|assistant\|>) |
# | Training samples | 300 (45 fixed) |
# | Epochs | 5 |
# | Effective batch size | 16 |
# | Label masking | Manual prompt masking (only assistant tokens in loss) |
# | Adapter location | `./tinyllama-nifty-signal-pod/adapter` |
# | MLflow runs | `./mlruns` |
# | HF Hub | See Cell 10 output |

# %%
print("\n" + "=" * 60)
print("FINE-TUNING COMPLETE")
print("=" * 60)
print(f"Adapter weights:    {ADAPTER_DIR}")
print(f"MLflow tracking:    {MLFLOW_TRACKING_URI}")
print(f"HuggingFace repo:   https://huggingface.co/{HF_REPO_ID}")
print(f"Timestamp:          {datetime.now().isoformat()}")
print("=" * 60)
