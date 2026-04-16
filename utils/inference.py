"""
utils/inference.py — Orchestrates the full prediction pipeline.

Pipeline:
  audio file path
      ↓ audio_processing.preprocess_audio()
  features tensor
      ↓ ModelAdapter.run()
  raw model output
      ↓ interpret_output()
  {"label": "Real"/"Fake", "confidence": float}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ⚠️  USER ACTION REQUIRED (Step 7 of README)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Your model may return:
  • Logits  (raw scores, no activation)    → use softmax / sigmoid
  • Probs   (model already applies softmax) → use directly
  • Single value (binary output)            → use sigmoid
  • Embeddings                              → add a head or use threshold

Modify interpret_output() below to match YOUR model's output.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import torch
import logging
from typing import Dict

from utils.audio_processing import preprocess_audio
from utils.model_adapter import ModelAdapter
from config import LABEL_MAP, THRESHOLD

log = logging.getLogger(__name__)


def interpret_output(raw_output: torch.Tensor) -> Dict[str, object]:
    """
    Convert raw model output → {"label": str, "confidence": float}

    Handles the three most common output formats:

    ──────────────────────────────────────────────────
    FORMAT 1 (DEFAULT): 2-class logits  →  (batch, 2)
      Model returns un-normalised scores for [class_0, class_1].
      Apply softmax to get probabilities.

    FORMAT 2: Single sigmoid output  →  (batch, 1)  or scalar
      Model returns P(spoof) directly after sigmoid.
      Threshold at THRESHOLD (0.5 by default).

    FORMAT 3: Model already returns probabilities  →  (batch, 2)
      Skip softmax; use values directly.
    ──────────────────────────────────────────────────
    """
    output = raw_output.squeeze()   # remove batch / extra dims → (2,) or scalar

    # ── FORMAT 1 (DEFAULT): 2-class logits ───────────────────────────────
    if output.dim() == 1 and output.shape[0] == 2:
        probs      = torch.softmax(output, dim=0)
        pred_index = probs.argmax().item()            # 0 or 1
        confidence = probs[pred_index].item()
        label      = LABEL_MAP.get(pred_index, "Unknown")
        log.debug("Softmax probs: %s → %s (%.2f%%)", probs.tolist(), label, confidence * 100)
        return {"label": label, "confidence": round(confidence * 100, 2)}

    # ── FORMAT 2: Single sigmoid value ───────────────────────────────────
    # Uncomment if your model returns a single score:
    #
    # if output.dim() == 0 or (output.dim() == 1 and output.shape[0] == 1):
    #     prob  = torch.sigmoid(output).item() if output.dim() == 0 else torch.sigmoid(output[0]).item()
    #     label = LABEL_MAP[1] if prob > THRESHOLD else LABEL_MAP[0]
    #     confidence = prob if prob > THRESHOLD else 1 - prob
    #     return {"label": label, "confidence": round(confidence * 100, 2)}

    # ── FORMAT 3: Model already outputs probabilities (2-class) ──────────
    # Uncomment if your model applies softmax internally:
    #
    # if output.dim() == 1 and output.shape[0] == 2:
    #     pred_index = output.argmax().item()
    #     confidence = output[pred_index].item()
    #     label      = LABEL_MAP.get(pred_index, "Unknown")
    #     return {"label": label, "confidence": round(confidence * 100, 2)}

    # ── FALLBACK ──────────────────────────────────────────────────────────
    log.warning(
        "Unexpected output shape %s. "
        "Edit interpret_output() in utils/inference.py to match your model.",
        output.shape,
    )
    return {"label": "Unknown", "confidence": 0.0}


class AntiSpoofingInference:
    """
    Stateful inference engine.
    Instantiated once at app startup; reused for every request.
    """

    def __init__(self, model: torch.nn.Module):
        self.adapter = ModelAdapter(model)

    def predict(self, audio_path: str) -> Dict[str, object]:
        """
        Run end-to-end prediction on a single audio file.

        Parameters
        ----------
        audio_path : str   absolute path to the uploaded audio file

        Returns
        -------
        result : dict  {"label": "Real"/"Fake", "confidence": float (0–100)}

        Raises
        ------
        ValueError   — bad audio file
        RuntimeError — model forward pass fails
        """
        log.info("Running inference on: %s", audio_path)

        try:
            features   = preprocess_audio(audio_path)
            raw_output = self.adapter.run(features)
            result     = interpret_output(raw_output)
        except ValueError:
            raise   # bubble up audio errors
        except Exception as e:
            log.error("Inference failed: %s", e, exc_info=True)
            raise RuntimeError(f"Model inference error: {e}") from e

        log.info("Prediction: %s (%.1f%%)", result["label"], result["confidence"])
        return result
