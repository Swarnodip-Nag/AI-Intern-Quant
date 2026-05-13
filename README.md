# NIFTY 50 Signal Pod — AI-SLM Intern Project

> Quant Singularity — Summer 2026 AI Research Engineer Screening

## Overview

A signal pod for NIFTY 50 options: a fine-tuned small language model (TinyLlama-1.1B)
that analyses market state snapshots and produces structured JSON trading signals,
governed by an orchestrator with deterministic suppression rules, with a RAG
augmentation experiment.

## Architecture

```
Market State → Orchestrator → [ADX Check] → Signal Pod (TinyLlama 4-bit) → [Parse Check] → [Conviction Check] → Output
                                   ↓                                              ↓                  ↓
                              NEUTRAL 0.0                                    NEUTRAL 0.0         NEUTRAL (keep conv)
                           (ADX_BELOW_THRESHOLD)                          (PARSE_FAILURE)     (LOW_CONVICTION)
```

### Orchestrator Rules (fixed by brief)
1. **ADX < 20** → suppress entirely, return NEUTRAL without calling model
2. **Parse failure** → return NEUTRAL, conviction 0.0, log raw output
3. **Conviction < 0.40** → downgrade direction to NEUTRAL

## Project Structure

```
├── src/
│   ├── config.py          — Constants, thresholds, schema definitions
│   ├── schema.py           — Signal validation and fallback generation
│   ├── data_audit.py       — Training data audit pipeline
│   ├── data_clean.py       — Data cleaning (fixes 45 corrupted rows)
│   ├── eval_suite.py       — Pre-training eval metrics with thresholds
│   ├── pod.py              — Model inference (CPU, 4-bit quantized)
│   ├── orchestrator.py     — 3-rule orchestrator wrapper
│   ├── rag_pipeline.py     — RAG experiment with ablation
│   └── run_evaluation.py   — Walk-forward evaluation pipeline
├── notebooks/
│   └── finetune_tinyllama.py  — Kaggle-ready training script (jupytext)
├── slm_intern_data/           — Provided data (unchanged)
├── cache/                     — MLflow runs, cleaned data, eval results
├── tests/                     — Unit tests (69 passing)
├── report.md                  — Full screening report (Sections 1–5)
├── requirements.txt
└── README.md
```

## Quick Start

### Setup
```bash
pip install -r requirements.txt
```

### Run Data Audit
```bash
python -m src.data_audit
```

### Clean Training Data
```bash
python -m src.data_clean
```

### Run Evaluation (simulation mode)
```bash
python -m src.run_evaluation
```

### Run Evaluation with RAG ablation
```bash
python -m src.run_evaluation --rag
```

### Run Evaluation with trained model
```bash
python -m src.run_evaluation --mode live --adapter-path cache/models/adapter
```

### Run Tests
```bash
python -m pytest tests/ -v
```

## Data Audit Findings

45 out of 300 training samples (rows 47–91) have **corrupted conviction fields**:
string values like `"high"`, `"moderate"`, `"0.8 (high)"` instead of float values.
These were fixed using a deterministic mapping before training.

| String Value         | Mapped Float |
|---------------------|-------------|
| `"0.8 (high)"`      | 0.80        |
| `"high"`            | 0.75        |
| `"moderate"`        | 0.50        |
| `"low"`             | 0.25        |
| `"high confidence"` | 0.75        |
| `"moderate confidence"` | 0.50    |
| `"strong"`          | 0.80        |
| `"weak"`            | 0.20        |

## Model Choice

**TinyLlama-1.1B** chosen over Phi-2 (2.7B) because:
- Fits comfortably on Kaggle T4 GPU with LoRA
- 4-bit quantized inference runs fast on CPU
- Smaller model = faster iteration with limited compute
- Structured JSON output doesn't require larger reasoning capacity

## Eval Thresholds (committed pre-training)

| Metric | Threshold | Type |
|--------|-----------|------|
| Directional accuracy (per window) | ≥ 0.40 | Pass/Fail |
| Schema pass rate | ≥ 0.95 | Pass/Fail |
| Parse failure rate | < 0.05 | Pass/Fail |
| Conviction calibration error | < 0.20 | Pass/Fail |

## Kaggle Notebook

**URL**: `https://www.kaggle.com/code/swarnodipnag/ai-intern-quant`

### Kaggle Setup Instructions
1. Create a Kaggle dataset named `nifty-signal-data`
2. Upload `cache/cleaned_data/finetune_instructions_cleaned.jsonl` to it
3. Create a new Kaggle notebook with T4 GPU accelerator
4. Upload `notebooks/finetune_tinyllama.py` and convert via:
   ```bash
   jupytext --to ipynb finetune_tinyllama.py
   ```
   Or paste cells manually from the `.py` file
5. Add your HuggingFace token as a Kaggle secret named `HF_TOKEN`
6. Set `HF_REPO_ID` in Cell 3 to your private HF repo name
7. Run all cells — training takes ~15-20 min on T4
8. After training, update this README with the notebook URL

## LoRA Adapter Weights

**HuggingFace Hub**: `Swarno-Coder/nifty-signal-pod-lora` or `https://drive.google.com/drive/folders/1uS7R4a2ZeDyG4JBs_tHY7FgGd3EPb11U?usp=sharing`

After Kaggle training:
- The adapter is auto-uploaded to HF Hub if `HF_TOKEN` is set
- Download `lora_adapter_export.zip` from Kaggle output → extract to `cache/models/adapter/`
- Download `mlruns_export.zip` from Kaggle output → extract to `cache/mlruns/`

## MLflow Tracking

All experiment runs tracked in `cache/mlruns/` from the first run.
MLflow is initialised before any training code executes.

## Tests

69 tests across 4 test modules, all passing:
- `test_schema.py` — 18 tests (signal validation, parsing, fallbacks)
- `test_orchestrator.py` — 21 tests (all 3 rules, precedence, logging)
- `test_eval_suite.py` — 20 tests (metrics, calibration, report generation)
- `test_data_audit.py` — 10 tests (audit findings, cleaning, mappings)

## Author

AI-SLM Intern Screening Submission
