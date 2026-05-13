"""
run_evaluation.py — Walk-forward evaluation pipeline for the signal pod.

Evaluates on days 31-60 in 5-day rolling windows (6 windows total).
Runs each market state through the orchestrator and collects metrics.

Usage:
    python -m src.run_evaluation                    # simulation mode
    python -m src.run_evaluation --mode live         # with trained model
    python -m src.run_evaluation --rag               # include RAG ablation
"""
import json, logging, argparse, sys
import pandas as pd
import numpy as np
from pathlib import Path

from src.config import (
    MARKET_STATES_FILE, TRAINING_DAYS, EVAL_WINDOW_SIZE,
    EVAL_RESULTS_DIR, MARKET_STATE_FEATURES,
)
from src.pod import SignalPod
from src.orchestrator import Orchestrator
from src.eval_suite import (
    generate_eval_report, print_eval_report, save_eval_report,
)
from src.rag_pipeline import run_ablation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-20s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_eval_data():
    """Load and split market_states.parquet into eval windows."""
    df = pd.read_parquet(MARKET_STATES_FILE)
    df["ts"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["ts"].dt.date
    dates = sorted(df["date"].unique())

    if len(dates) < TRAINING_DAYS + 1:
        raise ValueError(f"Need at least {TRAINING_DAYS+1} days, got {len(dates)}")

    eval_dates = dates[TRAINING_DAYS:]
    eval_df = df[df["date"].isin(eval_dates)].copy().reset_index(drop=True)

    logger.info(f"Eval data: {len(eval_df)} rows across {len(eval_dates)} days")
    logger.info(f"Eval date range: {eval_dates[0]} to {eval_dates[-1]}")

    # Assign windows (5-day rolling)
    date_to_window = {}
    for i, d in enumerate(eval_dates):
        date_to_window[d] = i // EVAL_WINDOW_SIZE

    eval_df["window"] = eval_df["date"].map(date_to_window)
    return eval_df, eval_dates


def run_pipeline(eval_df, pod, with_rag=False):
    """
    Run the full pipeline: pod -> orchestrator -> collect results.

    Returns all results needed for the eval report.
    """
    orchestrator = Orchestrator(pod)
    all_predictions = []
    all_labels = []
    all_reason_codes = []
    all_convictions = []
    all_vix_values = []
    window_assignments = []

    for idx, row in eval_df.iterrows():
        market_state = {k: row[k] for k in MARKET_STATE_FEATURES if k in row}
        label = row.get("label", "NEUTRAL")

        # Generate signal through orchestrator
        signal, log = orchestrator.process(market_state)

        all_predictions.append(signal)
        all_labels.append(label)
        all_reason_codes.append(log.reason_code)
        all_convictions.append(signal.get("conviction", 0.0))
        all_vix_values.append(row.get("vix_india", 15.0))
        window_assignments.append(row["window"])

        if (idx + 1) % 100 == 0:
            logger.info(f"Processed {idx+1}/{len(eval_df)} market states")

    # Window dates for reporting
    unique_windows = sorted(eval_df["window"].unique())
    window_dates = []
    for w in unique_windows:
        w_dates = eval_df[eval_df["window"] == w]["date"]
        window_dates.append((str(w_dates.min()), str(w_dates.max())))

    return {
        "predictions": all_predictions,
        "labels": all_labels,
        "reason_codes": all_reason_codes,
        "convictions": all_convictions,
        "vix_values": all_vix_values,
        "window_assignments": window_assignments,
        "window_dates": window_dates,
        "orchestrator_stats": orchestrator.get_stats(),
        "orchestrator_logs": orchestrator.get_logs(),
    }


def main():
    parser = argparse.ArgumentParser(description="Walk-forward evaluation")
    parser.add_argument("--mode", default="simulation", choices=["simulation", "live"])
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--rag", action="store_true", help="Run RAG ablation")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("NIFTY SIGNAL POD — WALK-FORWARD EVALUATION")
    logger.info(f"Mode: {args.mode}")
    logger.info("=" * 60)

    # Load eval data
    eval_df, eval_dates = load_eval_data()

    # Initialize pod
    pod = SignalPod(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        mode=args.mode,
    )

    # Run pipeline
    logger.info("\n--- Running main evaluation ---")
    results = run_pipeline(eval_df, pod)

    # Generate report
    report = generate_eval_report(
        all_predictions=results["predictions"],
        all_labels=results["labels"],
        all_reason_codes=results["reason_codes"],
        all_convictions=results["convictions"],
        all_vix_values=results["vix_values"],
        window_assignments=results["window_assignments"],
        window_dates=results["window_dates"],
    )

    # Print and save
    report_text = print_eval_report(report)
    save_eval_report(report)

    # Save orchestrator stats
    stats_path = EVAL_RESULTS_DIR / "orchestrator_stats.json"
    with open(stats_path, "w") as f:
        json.dump(results["orchestrator_stats"], f, indent=2)
    logger.info(f"Orchestrator stats saved to {stats_path}")

    # Save orchestrator logs
    logs_path = EVAL_RESULTS_DIR / "orchestrator_logs.json"
    with open(logs_path, "w") as f:
        json.dump(results["orchestrator_logs"][:20], f, indent=2, default=str)
    logger.info(f"Orchestrator logs (first 20) saved to {logs_path}")

    # RAG ablation
    if args.rag:
        logger.info("\n--- Running RAG ablation ---")
        eval_states = [{k: row[k] for k in MARKET_STATE_FEATURES if k in row}
                       for _, row in eval_df.iterrows()]
        eval_labels = eval_df["label"].tolist()
        ablation_results = run_ablation(pod, Orchestrator(pod), eval_states, eval_labels)
        logger.info("\nRAG Ablation Results:")
        logger.info(f"  No-RAG accuracy:   {ablation_results['no_rag']['accuracy']:.4f}")
        logger.info(f"  With-RAG accuracy: {ablation_results['with_rag']['accuracy']:.4f}")
        logger.info(f"  Conviction change: {ablation_results['conviction_change']['mean_diff']:.4f}")

    logger.info("\nEvaluation complete. Results in: %s", EVAL_RESULTS_DIR)
    return report


if __name__ == "__main__":
    main()
