# ⚡ Quick Start Guide

Get the anti-spoofing app running in 5 minutes!

## Prerequisites

- Python 3.8 or higher
- A trained PyTorch model (.pth file)

## Installation

```bash
# 1. Navigate to the project directory
cd anti_spoofing_app

# 2. Create virtual environment
python -m venv venv

# 3. Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

## Setup Your Model

```bash
# 5. Copy your trained model to the model directory
# Place it as: model/weights.pth
```

## Run

```bash
# 6. Start the Flask app
python app.py
```

## Access

Open your browser and go to:
```
http://localhost:5000
```

## First Test

1. Click or drag an audio file to upload
2. Click "Analyse Audio"
3. View the result: Real or Fake with confidence score

## ⚠️ If It Doesn't Work

The app is designed to be plug-and-play, but if you see errors:

1. **"Model weights not found"**
   - Place your model at `model/weights.pth`

2. **"State dict mismatch"**
   - Your model architecture doesn't match
   - See README.md Step 4 to define your architecture

3. **"Shape mismatch"**
   - Your model expects different input shape
   - See README.md Step 6 to adjust the adapter

4. **Wrong predictions**
   - Check audio settings in `config.py`
   - Verify sample rate matches your training

## Next Steps

For detailed integration instructions, see **README.md** — it covers:
- How to integrate ANY PyTorch model
- Common errors and fixes
- Model customization
- Production deployment

## Need Help?

1. Read the full README.md
2. Check the "Common Errors" section
3. Enable debug mode in config.py
4. Check console output for detailed errors
