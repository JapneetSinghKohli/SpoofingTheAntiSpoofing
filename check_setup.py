#!/usr/bin/env python3
"""
check_setup.py — Diagnostic script to verify your anti-spoofing app setup.

Run this script to check if everything is configured correctly before starting the app.

Usage:
    python check_setup.py
"""

import sys
import os
from pathlib import Path

# Color codes for terminal output
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RESET = '\033[0m'
BOLD = '\033[1m'

def print_header(text):
    print(f"\n{BOLD}{BLUE}{'='*70}{RESET}")
    print(f"{BOLD}{BLUE}{text.center(70)}{RESET}")
    print(f"{BOLD}{BLUE}{'='*70}{RESET}\n")

def print_success(text):
    print(f"{GREEN}✓{RESET} {text}")

def print_error(text):
    print(f"{RED}✗{RESET} {text}")

def print_warning(text):
    print(f"{YELLOW}⚠{RESET} {text}")

def print_info(text):
    print(f"{BLUE}ℹ{RESET} {text}")

def check_python_version():
    """Check if Python version is 3.8 or higher."""
    print_header("Python Version Check")
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    if version.major >= 3 and version.minor >= 8:
        print_success(f"Python {version_str} (✓ 3.8+)")
        return True
    else:
        print_error(f"Python {version_str} (✗ Need 3.8+)")
        print_info("Please upgrade to Python 3.8 or higher")
        return False

def check_dependencies():
    """Check if required packages are installed."""
    print_header("Dependency Check")
    
    required = {
        'flask': 'Flask',
        'torch': 'PyTorch',
        'torchaudio': 'torchaudio',
        'numpy': 'NumPy',
    }
    
    optional = {
        'soundfile': 'SoundFile (for better audio format support)',
        'safetensors': 'SafeTensors (for .safetensors model format)',
    }
    
    all_good = True
    
    print(f"{BOLD}Required packages:{RESET}")
    for module, name in required.items():
        try:
            __import__(module)
            print_success(f"{name} installed")
        except ImportError:
            print_error(f"{name} NOT installed")
            all_good = False
    
    print(f"\n{BOLD}Optional packages:{RESET}")
    for module, name in optional.items():
        try:
            __import__(module)
            print_success(f"{name} installed")
        except ImportError:
            print_warning(f"{name} NOT installed (optional)")
    
    if not all_good:
        print_info("\nInstall missing packages with: pip install -r requirements.txt")
    
    return all_good

def check_torch_device():
    """Check if CUDA is available."""
    print_header("PyTorch Device Check")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            device = torch.cuda.get_device_name(0)
            print_success(f"CUDA available: {device}")
            print_info(f"  CUDA version: {torch.version.cuda}")
        else:
            print_warning("CUDA not available — will use CPU")
            print_info("  For GPU support, install CUDA-enabled PyTorch")
            print_info("  See: https://pytorch.org/get-started/locally/")
        
        return True
    except Exception as e:
        print_error(f"Error checking PyTorch: {e}")
        return False

def check_file_structure():
    """Check if all required files and directories exist."""
    print_header("File Structure Check")
    
    required_files = [
        'app.py',
        'config.py',
        'requirements.txt',
        'model/model.py',
        'model/load_model.py',
        'utils/audio_processing.py',
        'utils/inference.py',
        'utils/model_adapter.py',
        'templates/index.html',
        'templates/result.html',
        'static/style.css',
    ]
    
    required_dirs = [
        'model',
        'utils',
        'templates',
        'static',
        'uploads',
    ]
    
    all_good = True
    
    print(f"{BOLD}Required directories:{RESET}")
    for dir_path in required_dirs:
        if os.path.isdir(dir_path):
            print_success(f"{dir_path}/")
        else:
            print_error(f"{dir_path}/ NOT FOUND")
            all_good = False
    
    print(f"\n{BOLD}Required files:{RESET}")
    for file_path in required_files:
        if os.path.isfile(file_path):
            print_success(file_path)
        else:
            print_error(f"{file_path} NOT FOUND")
            all_good = False
    
    return all_good

def check_model_weights():
    """Check if model weights file exists."""
    print_header("Model Weights Check")
    
    # List of supported model filenames
    model_dir = Path("model")
    possible_names = [
        "weights.pth", "weights.pt", "weights.bin",
        "model.pth", "model.pt", "model.bin",
        "pytorch_model.bin",
        "model.safetensors", "weights.safetensors",
        "checkpoint.ckpt", "model.ckpt", "last.ckpt",
    ]
    
    # Check if any model file exists
    found_models = []
    for name in possible_names:
        path = model_dir / name
        if path.exists():
            found_models.append(path)
    
    if found_models:
        for model_path in found_models:
            size_mb = model_path.stat().st_size / (1024 * 1024)
            print_success(f"Model found: {model_path}")
            print_info(f"  Size: {size_mb:.2f} MB")
        
        if len(found_models) > 1:
            print_warning(f"  Multiple models found — will use: {found_models[0].name}")
        
        return True
    else:
        print_error("No model weights found")
        print_info("  Supported formats: .pth, .pt, .bin, .safetensors, .ckpt")
        print_info("  Supported names:")
        for name in possible_names[:5]:
            print_info(f"    • model/{name}")
        print_info("    • ... and more (see MODEL_FORMATS_GUIDE.md)")
        return False

def check_config():
    """Check configuration settings."""
    print_header("Configuration Check")
    
    try:
        from config import (
            SAMPLE_RATE, MAX_AUDIO_DURATION, N_MELS,
            LABEL_MAP, THRESHOLD, DEBUG, SECRET_KEY
        )
        
        print_success("config.py loaded successfully")
        print_info(f"  Sample rate: {SAMPLE_RATE} Hz")
        print_info(f"  Max audio duration: {MAX_AUDIO_DURATION} seconds")
        print_info(f"  Mel bins: {N_MELS}")
        print_info(f"  Label map: {LABEL_MAP}")
        print_info(f"  Threshold: {THRESHOLD}")
        print_info(f"  Debug mode: {DEBUG}")
        
        if SECRET_KEY == "change-me-in-production":
            print_warning("  Secret key is default — change for production!")
        
        return True
    except ImportError as e:
        print_error(f"Cannot import config.py: {e}")
        return False
    except Exception as e:
        print_error(f"Error reading config: {e}")
        return False

def check_model_loading():
    """Try to load the model."""
    print_header("Model Loading Test")
    
    try:
        from model.load_model import load_model
        
        print_info("Attempting to load model...")
        model = load_model()
        
        print_success("Model loaded successfully!")
        print_info(f"  Model type: {type(model).__name__}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print_info(f"  Total parameters: {total_params:,}")
        print_info(f"  Trainable parameters: {trainable_params:,}")
        
        return True
    except FileNotFoundError:
        print_error("Model weights file not found")
        print_info("  Place your model at: model/weights.pth")
        return False
    except RuntimeError as e:
        print_error(f"Model loading failed: {e}")
        print_info("  This usually means architecture mismatch")
        print_info("  Check that model/model.py matches your training architecture")
        return False
    except Exception as e:
        print_error(f"Unexpected error: {e}")
        return False

def check_audio_processing():
    """Check if audio processing works."""
    print_header("Audio Processing Test")
    
    try:
        import torch
        import torchaudio
        from utils.audio_processing import preprocess_audio
        
        print_success("Audio processing modules imported")
        
        # Check torchaudio backends
        print_info(f"  torchaudio backend: {torchaudio.get_audio_backend()}")
        
        return True
    except ImportError as e:
        print_error(f"Cannot import audio processing: {e}")
        return False
    except Exception as e:
        print_error(f"Error: {e}")
        return False

def print_summary(results):
    """Print final summary."""
    print_header("Summary")
    
    total = len(results)
    passed = sum(results.values())
    
    if passed == total:
        print(f"{GREEN}{BOLD}✓ All checks passed! ({passed}/{total}){RESET}")
        print(f"\n{GREEN}You're ready to run the app:{RESET}")
        print(f"  {BOLD}python app.py{RESET}")
    else:
        failed = total - passed
        print(f"{RED}{BOLD}✗ {failed} check(s) failed ({passed}/{total} passed){RESET}")
        print(f"\n{YELLOW}Please fix the issues above before running the app.{RESET}")
        print(f"\n{BLUE}For help, see:{RESET}")
        print(f"  • README.md — Full integration guide")
        print(f"  • QUICKSTART.md — Quick setup guide")

def main():
    """Run all checks."""
    print(f"\n{BOLD}{BLUE}Anti-Spoofing App Setup Checker{RESET}")
    print(f"{BLUE}This script will verify your installation and configuration.{RESET}")
    
    results = {}
    
    results['Python Version'] = check_python_version()
    results['Dependencies'] = check_dependencies()
    results['PyTorch Device'] = check_torch_device()
    results['File Structure'] = check_file_structure()
    results['Model Weights'] = check_model_weights()
    results['Configuration'] = check_config()
    
    # Only try to load model if weights exist
    if results['Model Weights']:
        results['Model Loading'] = check_model_loading()
    
    results['Audio Processing'] = check_audio_processing()
    
    print_summary(results)
    
    # Exit with error code if any check failed
    if not all(results.values()):
        sys.exit(1)

if __name__ == '__main__':
    main()
