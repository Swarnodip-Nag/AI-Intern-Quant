"""
pod.py — NIFTY 50 signal pod: model inference on CPU with 4-bit quantization.

The pod loads a fine-tuned TinyLlama-1.1B + LoRA adapter, accepts a market
state dict, and returns raw JSON string output. The orchestrator handles
validation and suppression.

Supports two modes:
  1. Live mode:  loads actual model for inference
  2. Simulation mode: uses heuristic rules for testing without GPU/model
"""
import json, logging, uuid, math
from datetime import datetime, timezone, timedelta
from src.config import (
    BASE_MODEL, LORA_CONFIG, MODEL_CACHE_DIR,
    SYSTEM_PROMPT, INSTRUCTION_TEMPLATE_NO_RAG,
    INSTRUCTION_TEMPLATE_WITH_RAG, RAG_CONTEXT_TEMPLATE,
)
from src.schema import generate_signal_id, generate_timestamp

logger = logging.getLogger(__name__)
IST = timezone(timedelta(hours=5, minutes=30))


class SignalPod:
    """
    Signal pod for NIFTY 50 options.
    Wraps a fine-tuned SLM and produces structured JSON trading signals.
    """

    def __init__(self, model_path=None, adapter_path=None, mode="simulation"):
        """
        Args:
            model_path:   path to base model (or HF model ID)
            adapter_path: path to LoRA adapter weights
            mode:         "live" for actual model, "simulation" for heuristic
        """
        self.mode = mode
        self.model = None
        self.tokenizer = None

        if mode == "live":
            self._load_model(model_path or BASE_MODEL, adapter_path)
        else:
            logger.info("Pod running in SIMULATION mode (no model loaded)")

    def _load_model(self, model_path, adapter_path):
        """Load the 4-bit quantized model with LoRA adapter."""
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
            from peft import PeftModel
            import torch

            logger.info("Loading base model: %s", model_path)
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=str(MODEL_CACHE_DIR))
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, quantization_config=bnb_config,
                device_map="auto", cache_dir=str(MODEL_CACHE_DIR),
            )
            if adapter_path:
                logger.info("Loading LoRA adapter: %s", adapter_path)
                self.model = PeftModel.from_pretrained(self.model, adapter_path)
            self.model.eval()
            logger.info("Model loaded successfully")
        except ImportError as e:
            logger.warning("Could not load model (missing deps: %s). Falling back to simulation.", e)
            self.mode = "simulation"

    def generate(self, market_state: dict, rag_context: str = None) -> str:
        """
        Generate a trading signal from a market state.

        Args:
            market_state: dict with market features
            rag_context:  optional RAG context string

        Returns:
            Raw string output (JSON or invalid — orchestrator validates)
        """
        if self.mode == "simulation":
            return self._simulate(market_state)
        return self._model_inference(market_state, rag_context)

    def _model_inference(self, market_state: dict, rag_context: str = None) -> str:
        """Run actual model inference."""
        import torch

        market_json = json.dumps(market_state, separators=(",", ":"))

        if rag_context:
            prompt = INSTRUCTION_TEMPLATE_WITH_RAG.format(
                system_prompt=SYSTEM_PROMPT,
                rag_context=rag_context,
                market_state_json=market_json,
            )
        else:
            prompt = INSTRUCTION_TEMPLATE_NO_RAG.format(
                system_prompt=SYSTEM_PROMPT,
                market_state_json=market_json,
            )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.3,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return generated.strip()

    def _simulate(self, market_state: dict) -> str:
        """
        Heuristic simulation for testing without a model.
        Uses simple rule-based logic derived from market features.
        """
        spot = market_state.get("nifty_spot", 22000)
        iv = market_state.get("atm_iv", 15)
        skew = market_state.get("iv_skew_25d", 0)
        pcr = market_state.get("pcr", 1.0)
        adx = market_state.get("adx_14", 25)
        vix = market_state.get("vix_india", 15)
        dte = market_state.get("dte_nearest", 2)
        rvol = market_state.get("realized_vol_5d", 12)

        # Simple heuristic: bullish if PCR > 1.1 and skew positive, bearish otherwise
        score = 0.0
        score += (pcr - 1.0) * 2.0       # PCR > 1 is slightly bullish
        score += skew * 0.1               # positive skew slightly bullish
        score -= (vix - 15) * 0.02        # high VIX = uncertainty
        score += (adx - 25) * 0.01        # high ADX = stronger trend

        if score > 0.15:
            direction = "CE"
        elif score < -0.15:
            direction = "PE"
        else:
            direction = "NEUTRAL"

        # Conviction: based on how far from decision boundary
        raw_conviction = min(abs(score), 1.0)
        # Dampen in high-vol regime
        if vix > 20:
            raw_conviction *= 0.7
        conviction = round(max(0.05, min(0.85, raw_conviction)), 2)

        # Horizon: intraday if DTE <= 1, else next_session
        horizon = "intraday" if dte <= 1 else "next_session"

        signal = {
            "direction": direction,
            "conviction": conviction,
            "horizon": horizon,
            "signal_id": generate_signal_id(),
            "generated_at": generate_timestamp(),
        }
        return json.dumps(signal)
