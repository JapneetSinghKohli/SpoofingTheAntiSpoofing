"""
utils/model_adapter.py — Bridge between raw features and the model's expected input.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ⚠️  USER ACTION REQUIRED (Step 6 of README)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Every model expects tensors in a specific shape.
This file is the ONLY place you need to reshape tensors.

COMMON SHAPES:
  CNN on mel spec  →  (batch=1, channel=1, n_mels, time)
  Raw waveform RNN →  (batch=1, time)
  Transformer      →  (batch=1, time, features)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import torch
import logging
from model.load_model import get_device

log = logging.getLogger(__name__)

DEVICE = get_device()


class ModelAdapter:
    """
    Wraps a PyTorch model and handles:
      1. Moving tensors to the correct device
      2. Reshaping tensors to match model expectations
      3. Running a safe forward pass
      4. Returning raw model output (logits / probs / etc.)

    Usage:
        adapter = ModelAdapter(model)
        output  = adapter.run(features_tensor)
    """

    def __init__(self, model: torch.nn.Module):
        self.model  = model
        self.device = DEVICE

    def adapt_input(self, features: torch.Tensor) -> torch.Tensor:
        """
        Reshape features to match what the model expects.

        Current assumption (DEFAULT — mel spectrogram CNN):
            features shape: (1, n_mels, time)           ← from audio_processing.py
            model expects : (batch, channel, n_mels, time)

        ⚠️  USER: If your model expects a different shape, modify ONLY this method.

        Examples for common architectures:

        # Waveform model (1D input):
        #   features: (1, samples)
        #   x = features.unsqueeze(0)     → (1, 1, samples)   add batch dim

        # Transformer / LSTM (sequence first):
        #   features: (1, n_mels, time)
        #   x = features.squeeze(0).T.unsqueeze(0)  → (1, time, n_mels)

        # Already correct shape — no-op:
        #   x = features.unsqueeze(0)     → (1, 1, n_mels, time)
        """
        # features arriving from mel extraction: (1, n_mels, time)
        # CNN expects:                           (batch=1, ch=1, n_mels, time)
        x = features.unsqueeze(0)   # → (1, 1, n_mels, time)

        # Move to device AFTER reshaping (saves a copy if possible)
        x = x.to(self.device)

        log.debug("Adapter input shape: %s on %s", x.shape, self.device)
        return x

    def run(self, features: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass: reshape → device → model → raw output.

        Returns
        -------
        output : Tensor   — raw model output (logits or probabilities)
                            Shape depends on model; handled in inference.py
        """
        x = self.adapt_input(features)

        with torch.no_grad():               # no gradient tracking during inference
            output = self.model(x)

        log.debug("Model raw output: %s", output)
        return output


# ─────────────────────────────────────────────────────────────────────────────
# BONUS — Cosine Similarity (placeholder for speaker verification / robustness)
# ─────────────────────────────────────────────────────────────────────────────
def cosine_similarity(embedding_a: torch.Tensor, embedding_b: torch.Tensor) -> float:
    """
    Compute cosine similarity between two embedding vectors.

    Useful for:
      • Checking if two audio segments come from the same speaker.
      • Robustness testing (compare original vs. noisy version).

    Parameters
    ----------
    embedding_a, embedding_b : 1-D Tensors of same dimension

    Returns
    -------
    similarity : float  in range [-1, 1]
                 1.0 = identical, 0.0 = orthogonal, -1.0 = opposite
    """
    a = embedding_a.float().flatten()
    b = embedding_b.float().flatten()
    cos = torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0))
    return cos.item()


# ─────────────────────────────────────────────────────────────────────────────
# BONUS — Noise Robustness Test (placeholder)
# ─────────────────────────────────────────────────────────────────────────────
def add_gaussian_noise(waveform: torch.Tensor, snr_db: float = 20.0) -> torch.Tensor:
    """
    Add Gaussian noise at a specified SNR (dB) for robustness testing.

    Parameters
    ----------
    waveform : Tensor  shape (1, samples)
    snr_db   : float   Signal-to-Noise Ratio in dB (higher → less noise)

    Returns
    -------
    noisy_waveform : Tensor  same shape

    Usage:
        noisy = add_gaussian_noise(waveform, snr_db=15)
        # Then pass `noisy` through preprocess_audio → adapter → model
    """
    signal_power = waveform.pow(2).mean()
    snr_linear   = 10 ** (snr_db / 10)
    noise_power  = signal_power / snr_linear
    noise        = torch.randn_like(waveform) * noise_power.sqrt()
    return waveform + noise
