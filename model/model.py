"""
model/model.py — Define YOUR model architecture here.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ⚠️  USER ACTION REQUIRED
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
If you saved ONLY the state_dict (model.state_dict()), you MUST define
the exact same architecture here that you used during training.

If you saved the FULL model (torch.save(model, path)), you can skip this
file — just update load_model.py accordingly.

RULE: The architecture must EXACTLY match what was used during training.
      Even one extra layer will cause a "missing key" error.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Example skeleton below.  Replace with your real class.
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE: Simple CNN on mel spectrograms
# Replace this class with YOUR model class from your training script.
# ─────────────────────────────────────────────────────────────────────────────
class AntiSpoofModel(nn.Module):
    """
    Lightweight CNN baseline for audio anti-spoofing.

    Input  : (batch, 1, n_mels, time_frames)  — single-channel mel spectrogram
    Output : (batch, 2)                        — logits for [real, fake]

    ⚠️  If your model uses a different input shape or output format,
        modify the architecture AND update utils/model_adapter.py
        to reshape tensors accordingly.
    """

    def __init__(self, n_mels: int = 80, num_classes: int = 2):
        super().__init__()

        # Feature extractor — 3 conv blocks
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # → (B, 32, 80, T)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                               # → (B, 32, 40, T/2)

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # → (B, 64, 40, T/2)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                               # → (B, 64, 20, T/4)

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # → (B, 128, 20, T/4)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),                  # → (B, 128, 4, 4) — fixed size
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),                   # raw logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x  # shape: (batch, num_classes)


# ─────────────────────────────────────────────────────────────────────────────
# FACTORY FUNCTION — used by load_model.py
# ─────────────────────────────────────────────────────────────────────────────
def build_model(**kwargs) -> nn.Module:
    """
    Instantiate the model.  Pass any constructor kwargs from config here.
    Example:
        model = build_model(n_mels=80, num_classes=2)
    """
    return AntiSpoofModel(**kwargs)
