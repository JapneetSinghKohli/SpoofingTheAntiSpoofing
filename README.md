# 🎙️ Audio Anti-Spoofing Web Application

A production-ready Flask web application for detecting AI-generated or spoofed audio using deep learning. This system is designed to be **modular, robust, and easy to integrate with ANY PyTorch model**.

---

## 🎯 Key Features

- ✅ Upload audio files (WAV, FLAC, MP3, OGG, M4A)
- ✅ Real-time anti-spoofing detection
- ✅ Confidence score visualization
- ✅ Audio playback in browser
- ✅ Modern, responsive UI with drag-and-drop
- ✅ **Plug-and-play model integration** — bring your own trained model
- ✅ Flexible architecture supporting multiple input types (waveform, mel spectrogram, MFCC)
- ✅ CPU and GPU support with automatic device detection

---

## 📁 Project Structure

```
anti_spoofing_app/
│
├── app.py                      # Flask application entry point
├── config.py                   # Central configuration (MODIFY THIS FIRST)
│
├── model/
│   ├── model.py                # YOUR model architecture (USER MAY MODIFY)
│   ├── load_model.py           # Model loading logic (USER MAY MODIFY)
│   └── weights.pth             # YOUR trained model weights (USER MUST PROVIDE)
│
├── utils/
│   ├── audio_processing.py     # Audio loading & feature extraction (USER MAY MODIFY)
│   ├── inference.py            # Prediction pipeline (USER MAY MODIFY)
│   └── model_adapter.py        # Input/output adapter (USER MUST MODIFY)
│
├── templates/
│   ├── index.html              # Upload page
│   └── result.html             # Results page
│
├── static/
│   └── style.css               # Styling
│
├── uploads/                    # Temporary storage for uploaded files
│
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd anti_spoofing_app

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

**GPU Support (Optional):**
If you have a CUDA-enabled GPU, install PyTorch with CUDA support:

```bash
# For CUDA 11.8
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Place Your Model

Copy your trained model file to:
```
model/weights.pth
```

### 3. Run the Application

```bash
python app.py
```

Open your browser and navigate to:
```
http://localhost:5000
```

---

## 🔧 How to Use YOUR OWN MODEL

This is the **MOST IMPORTANT SECTION**. Follow these steps carefully to integrate your trained model.

### ⚠️ BEFORE YOU START

You need to know:
1. How you saved your model (full model vs. state_dict)
2. What input your model expects (waveform, mel spectrogram, MFCC, etc.)
3. What output your model returns (logits, probabilities, embeddings)
4. The exact architecture used during training

---

### 📝 Step 1 — Place Your Model File

**✨ NEW: Automatic Format Detection!**

The app now automatically detects and supports multiple formats:

| Format | Extension | Example Filename |
|--------|-----------|------------------|
| PyTorch Standard | `.pth`, `.pt` | `weights.pth`, `model.pth` |
| PyTorch Binary | `.bin` | `pytorch_model.bin`, `weights.bin` |
| SafeTensors | `.safetensors` | `model.safetensors` ⭐ Recommended |
| Lightning Checkpoint | `.ckpt` | `checkpoint.ckpt`, `last.ckpt` |

**Supported filenames (auto-detected):**
```
model/weights.pth          ✓ Most common
model/model.pth            ✓
model/pytorch_model.bin    ✓ Hugging Face format
model/model.safetensors    ✓ Safest & fastest
model/checkpoint.ckpt      ✓ PyTorch Lightning
```

**Just place your model file with any of these names — the app finds it automatically!**

📖 **For detailed format guide:** See `MODEL_FORMATS_GUIDE.md`

---

### 📝 Step 2 — (Optional) Install SafeTensors

If you're using `.safetensors` format (recommended for production):
```bash
pip install safetensors
```

This format is **safer and faster** than pickle-based formats.

---

### 📝 Step 3 — Define Your Model Architecture (If Using State Dict)

**✨ The app now automatically detects whether your model is a full model or state dict!**

If you saved your model as a **state dict** (most common):
```python
# During training, you did:
torch.save(model.state_dict(), "weights.pth")
# OR
torch.save({"model": model.state_dict(), ...}, "checkpoint.pth")
```

Then you MUST define your architecture in `model/model.py`.

If you saved the **full model object**:
```python
# During training, you did:
torch.save(model, "weights.pth")
```

Then you can skip this step — the app loads it directly!

---

### 📝 Step 4 — Define Your Model Architecture

If you saved your model as a state dict (see Step 3), you MUST define your model architecture in `model/model.py`.

**CRITICAL RULE:** The architecture must EXACTLY match what you used during training. Even one extra layer will cause a "missing key" error.

#### Example: Replace the `AntiSpoofModel` class

Open `model/model.py` and replace the example class with YOUR architecture:

```python
import torch
import torch.nn as nn

class AntiSpoofModel(nn.Module):
    """
    YOUR MODEL ARCHITECTURE HERE
    Copy this EXACTLY from your training script.
    """
    def __init__(self, n_mels: int = 80, num_classes: int = 2):
        super().__init__()
        
        # YOUR LAYERS HERE
        # Example:
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # ... more layers
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x

def build_model(**kwargs) -> nn.Module:
    return AntiSpoofModel(**kwargs)
```

**Common Architectures:**
- **CNN on mel spectrograms** — Already provided as example
- **ResNet / EfficientNet** — Import from torchvision and modify the final layer
- **LSTM / GRU** — Define recurrent layers
- **Transformer** — Use torch.nn.Transformer or import from transformers library

---

### 📝 Step 5 — Configure Input Features

Your model expects a specific input type. You need to match this in `utils/audio_processing.py`.

Open `utils/audio_processing.py` and scroll to the `preprocess_audio()` function (around line 150).

#### **Option A: Mel Spectrogram** (Default)
```python
features = extract_mel_spectrogram(waveform)   # ← DEFAULT
```
**Output shape:** `(1, n_mels, time_frames)`

#### **Option B: Raw Waveform**
```python
features = extract_waveform(waveform)
```
**Output shape:** `(1, max_samples)`

#### **Option C: MFCC**
```python
features = extract_mfcc(waveform)
```
**Output shape:** `(1, n_mfcc, time_frames)`

#### **Option D: Custom Features**
If your model uses LFCC, LFBE, or other features, implement your own extraction function following the same pattern.

**Uncomment EXACTLY ONE** of the feature extraction lines.

---

### 📝 Step 6 — Adjust Input Shape (CRITICAL)

Every model expects tensors in a specific shape. This is handled in `utils/model_adapter.py`.

Open `utils/model_adapter.py` and modify the `adapt_input()` method (around line 50).

#### **Common Shape Transformations:**

##### **CNN on Mel Spectrogram** (Default)
```python
# Input from audio_processing: (1, n_mels, time)
# Model expects: (batch, channel, n_mels, time)
x = features.unsqueeze(0)   # → (1, 1, n_mels, time)
```

##### **Waveform Model (1D CNN / RNN)**
```python
# Input: (1, samples)
# Model expects: (batch, channel, samples)
x = features.unsqueeze(0)   # → (1, 1, samples)
```

##### **Transformer / LSTM (Sequence-First)**
```python
# Input: (1, n_mels, time)
# Model expects: (batch, time, features)
x = features.squeeze(0).T.unsqueeze(0)  # → (1, time, n_mels)
```

##### **Already Correct Shape**
```python
# No transformation needed
x = features
```

**How to find the correct shape:**
1. Look at your training script
2. Find the first line where you pass data to the model
3. Print the shape: `print(x.shape)` before `model(x)`
4. Match that shape here

---

### 📝 Step 7 — Handle Model Output Format

Your model may return different output formats. This is handled in `utils/inference.py`.

Open `utils/inference.py` and modify the `interpret_output()` function (around line 30).

#### **Format 1: 2-Class Logits** (Default)
```python
# Model returns: (batch, 2) — raw scores for [class_0, class_1]
# Already handled by default code
```

#### **Format 2: Single Sigmoid Output**
Uncomment lines 50-55:
```python
if output.dim() == 0 or (output.dim() == 1 and output.shape[0] == 1):
    prob  = torch.sigmoid(output).item() if output.dim() == 0 else torch.sigmoid(output[0]).item()
    label = LABEL_MAP[1] if prob > THRESHOLD else LABEL_MAP[0]
    confidence = prob if prob > THRESHOLD else 1 - prob
    return {"label": label, "confidence": round(confidence * 100, 2)}
```

#### **Format 3: Model Already Returns Probabilities**
Uncomment lines 60-65:
```python
if output.dim() == 1 and output.shape[0] == 2:
    pred_index = output.argmax().item()
    confidence = output[pred_index].item()
    label      = LABEL_MAP.get(pred_index, "Unknown")
    return {"label": label, "confidence": round(confidence * 100, 2)}
```

#### **Format 4: Embeddings**
If your model returns embeddings, you need to add a classification head or use a threshold-based approach. Implement custom logic in this function.

---

### 📝 Step 8 — Configure Label Mapping

Open `config.py` and verify the `LABEL_MAP` (around line 40):

```python
# Default: Index 0 = Real, Index 1 = Fake
LABEL_MAP = {0: "Real", 1: "Fake"}

# If your model uses opposite convention:
# LABEL_MAP = {0: "Fake", 1: "Real"}
```

Also check the `THRESHOLD` for binary classification:
```python
THRESHOLD = 0.5  # Adjust if needed (e.g., 0.3 for more sensitive fake detection)
```

---

### 📝 Step 9 — Adjust Audio Settings (Optional)

If your model was trained on different audio parameters, update `config.py`:

```python
# Sample rate (most anti-spoofing datasets use 16 kHz)
SAMPLE_RATE = 16000  # Change to 22050, 44100, etc. if needed

# Audio duration (fixed-length input)
MAX_AUDIO_DURATION = 4  # seconds

# Mel spectrogram settings (if using mel features)
N_FFT = 512
HOP_LENGTH = 160
N_MELS = 80
FMIN = 20
FMAX = 8000  # Nyquist frequency for 16 kHz
```

---

### 📝 Step 10 — Test Your Integration

1. **Start the app:**
   ```bash
   python app.py
   ```

2. **Check the console output:**
   ```
   Using device: cuda  # or cpu
   ✅ Model loaded and ready.
   ```

3. **Upload a test audio file**

4. **If you see errors, check the console for details**

---

## ⚠️ Common Errors and Fixes

### ❌ Error: "weights.pth not found"
**Fix:** Place your model file at `model/weights.pth` or update `MODEL_WEIGHT` in `config.py`

### ❌ Error: "RuntimeError: Error(s) in loading state_dict"
**Cause:** Architecture mismatch between `model/model.py` and your trained model

**Fix:**
1. Copy your EXACT architecture from your training script to `model/model.py`
2. Ensure all layer names match
3. Check that you're using the same PyTorch version

**Debug tip:**
```python
# In model/load_model.py, add this before load_state_dict():
print("Model keys:", model.state_dict().keys())
print("Checkpoint keys:", state.keys())
# Compare the two lists to find mismatches
```

### ❌ Error: "RuntimeError: mat1 and mat2 shapes cannot be multiplied"
**Cause:** Input shape mismatch

**Fix:**
1. Add debug prints in `utils/model_adapter.py`:
   ```python
   def adapt_input(self, features: torch.Tensor) -> torch.Tensor:
       print(f"Features shape before: {features.shape}")
       x = features.unsqueeze(0)
       print(f"Features shape after: {x.shape}")
       return x.to(self.device)
   ```
2. Compare with the shape your model expects
3. Adjust the transformation in `adapt_input()`

### ❌ Error: "CUDA out of memory"
**Fix:**
1. Force CPU mode by editing `model/load_model.py`:
   ```python
   DEVICE = torch.device("cpu")  # Force CPU
   ```
2. Or reduce batch size (already 1 in this app)
3. Or reduce audio duration in `config.py`

### ❌ Error: "Unsupported or corrupt audio file"
**Fix:**
1. Ensure the file is a valid audio format
2. Try converting to WAV using ffmpeg:
   ```bash
   ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
   ```
3. Check that `soundfile` and `ffmpeg` are installed

### ❌ Wrong Predictions
**Possible causes:**
1. **Normalization mismatch** — Check if your training used different normalization
2. **Sample rate mismatch** — Verify `SAMPLE_RATE` in `config.py` matches training
3. **Feature extraction difference** — Ensure mel spectrogram parameters match training
4. **Training vs. inference mode** — Verify `model.eval()` is called (already done in `load_model.py`)

**Debug:**
```python
# In utils/audio_processing.py, add:
print(f"Feature stats: min={features.min()}, max={features.max()}, mean={features.mean()}")
# Compare with your training data statistics
```

---

## 🧪 Testing Your Model

### Basic Functionality Test

1. **Upload a known real audio sample**
   - Expected: Label = "Real", Confidence > 70%

2. **Upload a known fake/spoofed audio sample**
   - Expected: Label = "Fake", Confidence > 70%

3. **Upload a very short audio (< 1 second)**
   - Expected: Should still work (padded to MAX_AUDIO_DURATION)

4. **Upload a long audio (> 10 seconds)**
   - Expected: Should still work (trimmed to MAX_AUDIO_DURATION)

### Robustness Testing (Optional)

Use the bonus functions in `utils/model_adapter.py`:

```python
from utils.model_adapter import add_gaussian_noise
from utils.audio_processing import load_audio, normalize_audio

# Load clean audio
waveform, sr = load_audio("test.wav")
waveform = normalize_audio(waveform, sr)

# Add noise at different SNR levels
noisy_15db = add_gaussian_noise(waveform, snr_db=15)
noisy_10db = add_gaussian_noise(waveform, snr_db=10)
noisy_5db  = add_gaussian_noise(waveform, snr_db=5)

# Save and test through the web app
import torchaudio
torchaudio.save("noisy_15db.wav", noisy_15db, 16000)
```

---

## 🎨 Customization

### Change UI Colors

Edit `static/style.css` and modify the CSS variables:

```css
:root {
  --clr-purple-1 : #7c3aed;  /* Primary brand color */
  --clr-cyan     : #22d3ee;  /* Accent color */
  --clr-green    : #22c55e;  /* Real verdict color */
  --clr-red      : #ef4444;  /* Fake verdict color */
}
```

### Add More Audio Formats

Edit `config.py`:
```python
ALLOWED_EXTENSIONS = {"wav", "flac", "mp3", "ogg", "m4a", "aac", "opus"}
```

Note: Requires `ffmpeg` installed for non-standard formats.

### Change Upload Limit

Edit `config.py`:
```python
MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100 MB
```

---

## 📊 Model Performance Tips

### Improve Accuracy

1. **Use the same preprocessing as training**
   - Match sample rate, window size, hop length, etc.
   - Use identical normalization

2. **Ensemble multiple models**
   - Load multiple models and average their predictions
   - Implement in `utils/inference.py`

3. **Add data augmentation during training**
   - Time stretching, pitch shifting, noise injection
   - Makes the model more robust

### Optimize Inference Speed

1. **Use GPU if available**
   - Already handled automatically

2. **Use TorchScript (JIT compilation)**
   ```python
   # In model/load_model.py, after loading:
   model = torch.jit.script(model)
   ```

3. **Use ONNX Runtime**
   - Export model to ONNX format
   - Use onnxruntime for faster CPU inference

4. **Reduce audio duration**
   - Shorter audio = faster processing
   - Adjust `MAX_AUDIO_DURATION` in `config.py`

---

## 🔒 Security Considerations

### For Production Deployment

1. **Change the secret key** in `config.py`:
   ```python
   SECRET_KEY = "your-random-secret-key-here"
   ```

2. **Disable debug mode** in `config.py`:
   ```python
   DEBUG = False
   ```

3. **Add authentication** (not included in this version)

4. **Use HTTPS** with a reverse proxy (nginx, Apache)

5. **Limit upload rate** to prevent abuse

6. **Sanitize file uploads** (already done with UUID filenames)

7. **Set up proper logging** for monitoring

---

## 🚢 Deployment

### Local Development
```bash
python app.py
```

### Production with Gunicorn (Linux/Mac)
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Production with Waitress (Windows)
```bash
pip install waitress
waitress-serve --host=0.0.0.0 --port=5000 app:app
```

### Docker (Optional)
Create a `Dockerfile`:
```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5000
CMD ["python", "app.py"]
```

Build and run:
```bash
docker build -t anti-spoofing-app .
docker run -p 5000:5000 anti-spoofing-app
```

---

## 📚 Additional Resources

### Anti-Spoofing Datasets
- **ASVspoof 2019** — https://www.asvspoof.org/
- **ASVspoof 2021** — https://www.asvspoof.org/index2021.html
- **WaveFake** — https://zenodo.org/record/5642694

### Recommended Models
- **LCNN** (Light CNN) — Good baseline
- **RawNet2** — Raw waveform input
- **AASIST** — State-of-the-art (2021)
- **Wav2Vec 2.0** — Pre-trained transformer

### Useful Papers
- "ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech"
- "AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks"

---

## 🐛 Troubleshooting Checklist

Before asking for help, verify:

- [ ] Model file exists at `model/weights.pth`
- [ ] Architecture in `model/model.py` matches training
- [ ] Correct loading method enabled in `model/load_model.py`
- [ ] Feature extraction type matches model input
- [ ] Input shape transformation is correct in `model_adapter.py`
- [ ] Output interpretation matches model output format
- [ ] Label mapping is correct in `config.py`
- [ ] Audio settings match training parameters
- [ ] All dependencies are installed
- [ ] Python version is 3.8 or higher

---

## 📝 License

This project is provided as-is for educational and research purposes.

---

## 🙏 Acknowledgments

Built with:
- **Flask** — Web framework
- **PyTorch** — Deep learning
- **torchaudio** — Audio processing

---

## 📧 Support

If you encounter issues:
1. Check the "Common Errors" section above
2. Enable debug mode and check console output
3. Add print statements to trace the issue
4. Verify your model works in a standalone script first

---

**Happy Anti-Spoofing! 🎙️🔒**
