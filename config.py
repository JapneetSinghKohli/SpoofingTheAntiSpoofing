"""
config.py — Central configuration for the Anti-Spoofing Web App.

WHY THIS FILE EXISTS:
  Instead of scattering magic numbers across the codebase, we keep every
  tunable knob here. When a user adapts the app to their own model,
  this is the FIRST file they should read.
"""

import os

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR   = os.path.join(BASE_DIR, "uploads")
MODEL_WEIGHT = os.path.join(BASE_DIR, "model", "weights.pth")

os.makedirs(UPLOAD_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# AUDIO SETTINGS
# ─────────────────────────────────────────────
# WHY 16 kHz? Anti-spoofing datasets (ASVspoof) are mostly 16 kHz.
# Change to 22050 if your model was trained on 22 kHz audio.
SAMPLE_RATE   = 16000

# WHY 4 seconds? Short enough for fast inference, long enough to capture speech.
# Adjust MAX_AUDIO_DURATION if your model expects a different fixed length.
MAX_AUDIO_DURATION = 4       # seconds
MAX_SAMPLES   = SAMPLE_RATE * MAX_AUDIO_DURATION  # 64 000 samples

# ─────────────────────────────────────────────
# MEL SPECTROGRAM SETTINGS
# (Only relevant when your model uses mel spectrograms as input)
# ─────────────────────────────────────────────
N_FFT        = 512
HOP_LENGTH   = 160           # 10 ms hop at 16 kHz
N_MELS       = 80            # number of mel filter banks
FMIN         = 20            # lowest frequency (Hz)
FMAX         = 8000          # highest frequency (Hz) — Nyquist for 16 kHz

# ─────────────────────────────────────────────
# INFERENCE SETTINGS
# ─────────────────────────────────────────────
# LABEL_MAP maps the model's output index → human-readable label.
# Index 0 = bonafide (real), Index 1 = spoof (fake) — common in ASVspoof.
# REVERSE if your model uses opposite convention.
LABEL_MAP = {0: "Real", 1: "Fake"}

# Threshold for binary classification when sigmoid output is used.
# Scores > THRESHOLD → Fake, else → Real.
THRESHOLD = 0.5

# ─────────────────────────────────────────────
# FLASK SETTINGS
# ─────────────────────────────────────────────
ALLOWED_EXTENSIONS = {"wav", "flac", "mp3", "ogg", "m4a"}
MAX_CONTENT_LENGTH = 50 * 1024 * 1024   # 50 MB upload limit
SECRET_KEY         = "change-me-in-production"
DEBUG              = True
