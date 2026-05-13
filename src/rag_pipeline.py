"""
rag_pipeline.py — RAG experiment: retrieval-augmented generation for the signal pod.

Uses the provided retrieve.py (unmodified) to fetch similar historical episodes
and constructs prompts with/without retrieval context.

The experiment:
  - Condition A (no-RAG):   base prompt only
  - Condition B (with-RAG): base prompt + 3 retrieved episodes

Run ablation across the full walk-forward eval set and compare:
  - Directional accuracy
  - Conviction changes
  - Schema pass rate
"""
import json, logging, sys
from pathlib import Path

from src.config import (
    RAG_CONTEXT_TEMPLATE, DATA_DIR, EVAL_RESULTS_DIR,
)

logger = logging.getLogger(__name__)

# Import the provided retrieve function (do NOT modify)
sys.path.insert(0, str(DATA_DIR))
try:
    from retrieve import retrieve
except ImportError:
    logger.warning("Could not import retrieve.py — RAG will be disabled")
    retrieve = None


def format_episode_context(episodes: list, k: int = 3) -> str:
    """
    Format retrieved episodes into a context string for the prompt.

    Args:
        episodes: list of episode dicts from retrieve()
        k: number of episodes

    Returns:
        Formatted context string
    """
    parts = []
    for i, ep in enumerate(episodes):
        ms = ep.get("market_state", {})
        parts.append(
            f"Episode {i+1} ({ep.get('regime', 'unknown')}):\n"
            f"  ADX: {ms.get('adx_14', '?')}, VIX: {ms.get('vix_india', '?')}, "
            f"PCR: {ms.get('pcr', '?')}, IV Skew: {ms.get('iv_skew_25d', '?')}\n"
            f"  Outcome: {ep.get('outcome', '?')} — {ep.get('outcome_description', '')}\n"
            f"  Summary: {ep.get('summary', '')}"
        )
    context = RAG_CONTEXT_TEMPLATE.format(
        k=k,
        episodes="\n".join(parts),
    )
    return context


def get_rag_context(market_state: dict, k: int = 3) -> str | None:
    """
    Retrieve similar episodes and format as context.

    Returns None if retrieve is unavailable.
    """
    if retrieve is None:
        logger.warning("retrieve() not available — returning no context")
        return None

    episodes = retrieve(market_state, k=k)
    if not episodes:
        return None

    return format_episode_context(episodes, k=k)


def run_ablation(pod, orchestrator, eval_data: list, labels: list):
    """
    Run the two-condition RAG ablation experiment.

    Args:
        pod:          SignalPod instance
        orchestrator: Orchestrator instance
        eval_data:    list of market state dicts
        labels:       list of ground-truth direction labels

    Returns:
        dict with results for both conditions
    """
    from src.eval_suite import compute_directional_accuracy

    results = {"no_rag": [], "with_rag": []}
    convictions_no_rag = []
    convictions_with_rag = []
    predictions_no_rag = []
    predictions_with_rag = []

    for i, (ms, label) in enumerate(zip(eval_data, labels)):
        # Condition A: No RAG
        orchestrator.reset()
        raw_no_rag = pod.generate(ms, rag_context=None)
        signal_no_rag, log_no_rag = orchestrator.process(ms, raw_output=raw_no_rag)
        predictions_no_rag.append(signal_no_rag.get("direction", "NEUTRAL"))
        convictions_no_rag.append(signal_no_rag.get("conviction", 0.0))
        results["no_rag"].append({
            "market_state": ms,
            "label": label,
            "signal": signal_no_rag,
            "reason": log_no_rag.reason_code,
        })

        # Condition B: With RAG
        orchestrator.reset()
        rag_context = get_rag_context(ms) if retrieve else None
        raw_with_rag = pod.generate(ms, rag_context=rag_context)
        signal_with_rag, log_with_rag = orchestrator.process(ms, raw_output=raw_with_rag)
        predictions_with_rag.append(signal_with_rag.get("direction", "NEUTRAL"))
        convictions_with_rag.append(signal_with_rag.get("conviction", 0.0))
        results["with_rag"].append({
            "market_state": ms,
            "label": label,
            "signal": signal_with_rag,
            "reason": log_with_rag.reason_code,
        })

        if (i + 1) % 50 == 0:
            logger.info(f"Ablation progress: {i+1}/{len(eval_data)}")

    # Compute metrics
    acc_no_rag = compute_directional_accuracy(predictions_no_rag, labels)
    acc_with_rag = compute_directional_accuracy(predictions_with_rag, labels)

    import numpy as np
    conv_no_rag = np.array(convictions_no_rag)
    conv_with_rag = np.array(convictions_with_rag)
    conv_diff = conv_with_rag - conv_no_rag

    ablation_report = {
        "no_rag": {
            "accuracy": acc_no_rag.value,
            "accuracy_ci": [acc_no_rag.ci_lower, acc_no_rag.ci_upper],
            "mean_conviction": float(conv_no_rag.mean()),
        },
        "with_rag": {
            "accuracy": acc_with_rag.value,
            "accuracy_ci": [acc_with_rag.ci_lower, acc_with_rag.ci_upper],
            "mean_conviction": float(conv_with_rag.mean()),
        },
        "conviction_change": {
            "mean_diff": float(conv_diff.mean()),
            "std_diff": float(conv_diff.std()),
            "pct_increased": float((conv_diff > 0).mean()),
            "pct_decreased": float((conv_diff < 0).mean()),
        },
        "n_samples": len(eval_data),
    }

    # Save
    report_path = EVAL_RESULTS_DIR / "rag_ablation_report.json"
    with open(report_path, "w") as f:
        json.dump(ablation_report, f, indent=2)
    logger.info("RAG ablation report saved to %s", report_path)

    return ablation_report
