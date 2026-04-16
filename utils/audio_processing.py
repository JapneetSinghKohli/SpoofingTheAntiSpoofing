"""
utils/audio_processing.py — Load and preprocess audio into model-ready features.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ⚠️  USER ACTION REQUIRED (Step 5 of README)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Check what INPUT your model expects:

  A. Raw waveform    → use extract_waveform()
  B. Mel spectrogram → use extract_mel_spectrogram()  ← DEFAULT
  C. MFCC            → use extract_mfcc()
  D. LFCCs / LFBE   → implement your own, same pattern

Return the tensor from preprocess_audio() that matches your model.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
import logging
from pathlib import Path

from config import (
    SAMPLE_RATE,
    MAX_SAMPLES,
    N_FFT,
    HOP_LENGTH,
    N_MELS,
    FMIN,
    FMAX,
)

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load audio from disk
# ─────────────────────────────────────────────────────────────────────────────
def load_audio(path: str) -> tuple[torch.Tensor, int]:
    """
    Load an audio file and return (waveform, sample_rate).

    Supported formats: WAV, FLAC, MP3 (via ffmpeg), OGG, M4A.

    Returns
    -------
    waveform   : Tensor  shape (channels, samples)
    orig_sr    : int     original sample rate
    """
    try:
        waveform, orig_sr = torchaudio.load(path)
    except Exception as e:
        log.error("Cannot load audio '%s': %s", path, e)
        raise ValueError(f"Unsupported or corrupt audio file: {Path(path).name}") from e

    return waveform, orig_sr


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Convert to mono + resample to target sample rate
# ─────────────────────────────────────────────────────────────────────────────
def normalize_audio(waveform: torch.Tensor, orig_sr: int) -> torch.Tensor:
    """
    1. Mix down to mono  (mean across channels)
    2. Resample to SAMPLE_RATE defined in config.py
    3. Pad or trim to MAX_SAMPLES for a fixed-length tensor

    Returns
    -------
    mono_wave : Tensor  shape (1, MAX_SAMPLES)
    """
    # Mono
    if waveform.shape[0] > 1:
        # WHY mean() and not waveform[0]?
        # Averaging preserves energy from all mics / channels.
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample
    if orig_sr != SAMPLE_RATE:
        resampler = T.Resample(orig_freq=orig_sr, new_freq=SAMPLE_RATE)
        waveform  = resampler(waveform)
        log.debug("Resampled %d Hz → %d Hz", orig_sr, SAMPLE_RATE)

    # Pad / trim to fixed length
    n = waveform.shape[-1]
    if n < MAX_SAMPLES:
        # Zero-pad on the right
        pad = MAX_SAMPLES - n
        waveform = torch.nn.functional.pad(waveform, (0, pad))
        log.debug("Padded audio by %d samples", pad)
    elif n > MAX_SAMPLES:
        waveform = waveform[:, :MAX_SAMPLES]
        log.debug("Trimmed audio to %d samples", MAX_SAMPLES)

    return waveform  # (1, MAX_SAMPLES)


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTORS
# ─────────────────────────────────────────────────────────────────────────────

def extract_waveform(waveform: torch.Tensor) -> torch.Tensor:
    """
    Return the raw waveform normalised to [-1, 1].
    Use this if your model takes raw audio directly.

    Output shape: (1, MAX_SAMPLES)
    """
    # Peak normalise — avoids clipping artifacts
    peak = waveform.abs().max()
    if peak > 0:
        waveform = waveform / peak
    return waveform


def extract_mel_spectrogram(waveform: torch.Tensor) -> torch.Tensor:
    """
    Compute log-mel spectrogram.

    Output shape: (1, N_MELS, time_frames)
    WHY log?  Log-scale better represents human loudness perception;
              also helps gradient flow in CNNs.
    """
    mel_transform = T.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        f_min=FMIN,
        f_max=FMAX,
    )
    to_db = T.AmplitudeToDB(stype="power", top_db=80)

    mel = mel_transform(waveform)   # (1, N_MELS, T)
    mel = to_db(mel)                # convert to dB scale

    # Normalize to [0, 1] — stabilises training-compatible range
    mel_min = mel.min()
    mel_max = mel.max()
    eps     = 1e-9
    mel     = (mel - mel_min) / (mel_max - mel_min + eps)

    return mel   # (1, N_MELS, time_frames)


def extract_mfcc(waveform: torch.Tensor, n_mfcc: int = 40) -> torch.Tensor:
    """
    Compute Mel Frequency Cepstral Coefficients (MFCCs).

    Output shape: (1, n_mfcc, time_frames)
    Use this if your model was trained on MFCCs.
    """
    mfcc_transform = T.MFCC(
        sample_rate=SAMPLE_RATE,
        n_mfcc=n_mfcc,
        melkwargs={
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "n_mels": N_MELS,
            "f_min": FMIN,
            "f_max": FMAX,
        },
    )
    mfcc = mfcc_transform(waveform)  # (1, n_mfcc, T)

    # Instance normalisation: zero-mean, unit-variance per utterance
    mean = mfcc.mean(dim=-1, keepdim=True)
    std  = mfcc.std(dim=-1, keepdim=True) + 1e-9
    mfcc = (mfcc - mean) / std

    return mfcc   # (1, n_mfcc, time_frames)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT — called by inference.py
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_audio(path: str) -> torch.Tensor:
    """
    Full pipeline: file path → model-ready tensor.

    ⚠️  USER: Change the return statement to match your model's input format.

    Returns
    -------
    features : Tensor  (ready to feed to model_adapter.adapt_input())
    """
    waveform, orig_sr = load_audio(path)
    waveform          = normalize_audio(waveform, orig_sr)

    # ── SELECT YOUR FEATURE TYPE ──────────────────────────────────────────
    # Uncomment EXACTLY ONE of the lines below:

    features = extract_mel_spectrogram(waveform)   # ← DEFAULT (mel spec)
    # features = extract_waveform(waveform)         # ← Raw waveform
    # features = extract_mfcc(waveform)             # ← MFCC
    # ─────────────────────────────────────────────────────────────────────

    log.debug("Extracted features shape: %s", features.shape)
    return features
