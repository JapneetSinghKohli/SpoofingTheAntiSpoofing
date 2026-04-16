"""
model/load_model.py — Responsible for loading model weights onto the correct device.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ⚠️  USER ACTION REQUIRED
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
This loader automatically detects and supports multiple model formats:
  • .pth / .pt          (PyTorch standard)
  • .bin                (PyTorch binary / Hugging Face)
  • .safetensors        (Safe Tensors format)
  • .ckpt               (PyTorch Lightning checkpoints)

Place your model file in the model/ directory with any of these names:
  • weights.pth / weights.pt / weights.bin
  • model.pth / model.pt / model.bin
  • pytorch_model.bin
  • model.safetensors
  • checkpoint.ckpt / model.ckpt

The loader will automatically find and load it!
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import torch
import logging
import os
from pathlib import Path
from config import MODEL_WEIGHT

log = logging.getLogger(__name__)

# Resolve device once at import time — GPU if available, else CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info("Using device: %s", DEVICE)

# Try to import safetensors if available
try:
    from safetensors.torch import load_file as load_safetensors
    SAFETENSORS_AVAILABLE = True
    log.info("✓ SafeTensors support enabled")
except ImportError:
    SAFETENSORS_AVAILABLE = False
    log.info("ℹ SafeTensors not installed (optional). Install with: pip install safetensors")


def find_model_file():
    """
    Automatically find model file in the model/ directory.
    
    Searches for common model file names and formats:
      - weights.pth, weights.pt, weights.bin
      - model.pth, model.pt, model.bin
      - pytorch_model.bin
      - model.safetensors
      - checkpoint.ckpt, model.ckpt
    
    Returns
    -------
    str : Path to the found model file
    
    Raises
    ------
    FileNotFoundError : If no model file is found
    """
    model_dir = Path(MODEL_WEIGHT).parent
    
    # List of common model file names (in priority order)
    possible_names = [
        # Standard PyTorch formats
        "weights.pth", "weights.pt", "weights.bin",
        "model.pth", "model.pt", "model.bin",
        # Hugging Face format
        "pytorch_model.bin",
        # SafeTensors format
        "model.safetensors", "weights.safetensors",
        # PyTorch Lightning checkpoints
        "checkpoint.ckpt", "model.ckpt", "last.ckpt",
    ]
    
    # Check if the configured MODEL_WEIGHT exists
    if os.path.exists(MODEL_WEIGHT):
        log.info("Found model at configured path: %s", MODEL_WEIGHT)
        return MODEL_WEIGHT
    
    # Search for model files
    for name in possible_names:
        path = model_dir / name
        if path.exists():
            log.info("Auto-detected model file: %s", path)
            return str(path)
    
    # If nothing found, raise error with helpful message
    raise FileNotFoundError(
        f"No model file found in {model_dir}/\n"
        f"Searched for: {', '.join(possible_names)}\n"
        f"Please place your model file in the model/ directory with one of these names."
    )


def load_safetensors_weights(model_path: str):
    """
    Load weights from a SafeTensors file.
    
    Parameters
    ----------
    model_path : str
        Path to the .safetensors file
    
    Returns
    -------
    dict : State dictionary
    """
    if not SAFETENSORS_AVAILABLE:
        raise ImportError(
            "SafeTensors is not installed. Install it with:\n"
            "  pip install safetensors"
        )
    
    log.info("Loading SafeTensors file: %s", model_path)
    state_dict = load_safetensors(model_path)
    return state_dict


def load_checkpoint_weights(model_path: str):
    """
    Load weights from a PyTorch Lightning checkpoint (.ckpt).
    
    Parameters
    ----------
    model_path : str
        Path to the .ckpt file
    
    Returns
    -------
    dict : State dictionary
    """
    log.info("Loading PyTorch Lightning checkpoint: %s", model_path)
    checkpoint = torch.load(model_path, map_location=DEVICE)
    
    # PyTorch Lightning checkpoints have state_dict nested
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        # Remove 'model.' prefix if present (common in Lightning)
        state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}
        return state_dict
    
    return checkpoint


def extract_state_dict(loaded_data):
    """
    Extract state_dict from various checkpoint formats.
    
    Handles:
      - Raw state_dict
      - {"model": state_dict, ...}
      - {"state_dict": state_dict, ...}
      - {"model_state_dict": state_dict, ...}
      - Full model object
    
    Parameters
    ----------
    loaded_data : dict or nn.Module
        The loaded checkpoint data
    
    Returns
    -------
    dict or nn.Module : Extracted state dict or model
    """
    # If it's already a model, return it
    if isinstance(loaded_data, torch.nn.Module):
        log.info("Loaded data is a full model object")
        return loaded_data
    
    # If it's a dict, try to extract state_dict
    if isinstance(loaded_data, dict):
        # Common keys for state_dict
        for key in ["model", "state_dict", "model_state_dict", "net"]:
            if key in loaded_data:
                log.info(f"Extracted state_dict from key: '{key}'")
                return loaded_data[key]
        
        # Check if it looks like a state_dict (has layer names)
        # State dicts typically have keys like "conv1.weight", "fc.bias", etc.
        sample_keys = list(loaded_data.keys())[:5]
        if any("." in k or "weight" in k or "bias" in k for k in sample_keys):
            log.info("Loaded data appears to be a raw state_dict")
            return loaded_data
        
        log.warning(
            "Checkpoint contains dict but no recognized state_dict key. "
            f"Available keys: {list(loaded_data.keys())}"
        )
    
    return loaded_data


def load_model():
    """
    Automatically detect and load the anti-spoofing model.
    
    Supports multiple formats:
      • .pth / .pt          (PyTorch standard)
      • .bin                (PyTorch binary / Hugging Face)
      • .safetensors        (Safe Tensors format)
      • .ckpt               (PyTorch Lightning checkpoints)
    
    Automatically handles:
      • Full model objects
      • State dictionaries
      • Nested checkpoint formats
    
    Returns
    -------
    model : torch.nn.Module
        Model with weights loaded, moved to DEVICE, set to eval mode.
    
    Raises
    ------
    FileNotFoundError  — if no model file is found
    RuntimeError       — if architecture vs weights mismatch
    """
    
    # ──────────────────────────────────────────────────────────────────────
    # STEP 1: Find the model file
    # ──────────────────────────────────────────────────────────────────────
    try:
        model_path = find_model_file()
    except FileNotFoundError as e:
        log.error(str(e))
        raise
    
    file_ext = Path(model_path).suffix.lower()
    log.info(f"Loading model from: {model_path} (format: {file_ext})")
    
    # ──────────────────────────────────────────────────────────────────────
    # STEP 2: Load the file based on format
    # ──────────────────────────────────────────────────────────────────────
    try:
        if file_ext == ".safetensors":
            # SafeTensors format
            state_dict = load_safetensors_weights(model_path)
            loaded_data = state_dict
            
        elif file_ext == ".ckpt":
            # PyTorch Lightning checkpoint
            loaded_data = load_checkpoint_weights(model_path)
            
        else:
            # Standard PyTorch formats (.pth, .pt, .bin)
            loaded_data = torch.load(model_path, map_location=DEVICE, weights_only=False)
        
        log.info(f"✓ File loaded successfully (type: {type(loaded_data).__name__})")
        
    except Exception as e:
        log.error(f"Failed to load model file: {e}")
        raise RuntimeError(f"Could not load model from {model_path}: {e}") from e
    
    # ──────────────────────────────────────────────────────────────────────
    # STEP 3: Determine if it's a full model or state_dict
    # ──────────────────────────────────────────────────────────────────────
    extracted = extract_state_dict(loaded_data)
    
    # If it's a full model, use it directly
    if isinstance(extracted, torch.nn.Module):
        model = extracted
        log.info("Using loaded model object directly")
    
    # Otherwise, it's a state_dict — need to build architecture
    else:
        log.info("Loading state_dict into model architecture")
        from model.model import build_model
        
        try:
            model = build_model()
            model.load_state_dict(extracted, strict=True)
            log.info("✓ State dict loaded successfully")
            
        except RuntimeError as e:
            # Try non-strict loading
            log.warning("Strict loading failed, trying non-strict mode...")
            try:
                missing, unexpected = model.load_state_dict(extracted, strict=False)
                if missing:
                    log.warning(f"Missing keys: {missing}")
                if unexpected:
                    log.warning(f"Unexpected keys: {unexpected}")
                log.info("✓ State dict loaded (non-strict mode)")
            except Exception as e2:
                log.error(
                    "State dict mismatch — architecture in model.py doesn't match weights.\n"
                    f"Details: {e2}"
                )
                raise RuntimeError(
                    "Failed to load state dict. Ensure model/model.py defines the "
                    "exact same architecture used during training."
                ) from e2
    
    # ──────────────────────────────────────────────────────────────────────
    # STEP 4: Finalize model
    # ──────────────────────────────────────────────────────────────────────
    model.to(DEVICE)
    model.eval()  # CRITICAL: disables dropout / batchnorm training mode
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    log.info("=" * 60)
    log.info("✓ Model loaded successfully!")
    log.info(f"  Device: {DEVICE}")
    log.info(f"  Total parameters: {total_params:,}")
    log.info(f"  Trainable parameters: {trainable_params:,}")
    log.info(f"  Model file: {Path(model_path).name}")
    log.info("=" * 60)
    
    return model


# Expose device so inference.py can move tensors to the same device
def get_device() -> torch.device:
    return DEVICE
