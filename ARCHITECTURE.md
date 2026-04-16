# 🏗️ Architecture Overview

This document explains the system design and data flow of the anti-spoofing web application.

---

## 🎯 Design Philosophy

This application follows these core principles:

1. **Modularity** — Each component has a single, clear responsibility
2. **Adaptability** — Easy to plug in any PyTorch model without breaking the system
3. **Separation of Concerns** — Model logic, audio processing, and web interface are decoupled
4. **Fail-Safe** — Graceful error handling at every layer
5. **Production-Ready** — Proper logging, security, and performance considerations

---

## 📊 System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         USER BROWSER                            │
│  (Upload audio file via drag-and-drop or file picker)          │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                      FLASK WEB SERVER                           │
│                         (app.py)                                │
│  • Route handling                                               │
│  • File validation                                              │
│  • Error handling                                               │
│  • Response rendering                                           │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                   INFERENCE ENGINE                              │
│                  (utils/inference.py)                           │
│  • Orchestrates the prediction pipeline                         │
│  • Calls audio processing                                       │
│  • Calls model adapter                                          │
│  • Interprets model output                                      │
└────────────────────────────┬────────────────────────────────────┘
                             │
                ┌────────────┴────────────┐
                ▼                         ▼
┌──────────────────────────┐  ┌──────────────────────────┐
│   AUDIO PROCESSING       │  │    MODEL ADAPTER         │
│ (utils/audio_processing) │  │ (utils/model_adapter.py) │
│                          │  │                          │
│ • Load audio file        │  │ • Reshape tensors        │
│ • Convert to mono        │  │ • Move to device         │
│ • Resample to target SR  │  │ • Run model forward      │
│ • Pad/trim to fixed len  │  │ • Return raw output      │
│ • Extract features:      │  │                          │
│   - Mel spectrogram      │  │                          │
│   - Raw waveform         │  │                          │
│   - MFCC                 │  │                          │
└──────────────────────────┘  └────────────┬─────────────┘
                                           │
                                           ▼
                              ┌──────────────────────────┐
                              │      PYTORCH MODEL       │
                              │    (model/model.py)      │
                              │                          │
                              │ • User-defined arch      │
                              │ • Loaded weights         │
                              │ • Forward pass           │
                              │ • Returns logits/probs   │
                              └──────────────────────────┘
```

---

## 🔄 Data Flow

### 1. Upload Phase

```
User uploads audio.wav
    ↓
Flask receives POST /predict
    ↓
Validate file extension (WAV, FLAC, MP3, etc.)
    ↓
Generate safe UUID filename
    ↓
Save to uploads/ directory
    ↓
Pass file path to inference engine
```

### 2. Preprocessing Phase

```
File path: uploads/abc123.wav
    ↓
Load audio with torchaudio
    ↓
Convert to mono (if stereo)
    ↓
Resample to 16 kHz (configurable)
    ↓
Pad or trim to 4 seconds (64,000 samples)
    ↓
Extract features (mel spectrogram by default)
    ↓
Output: Tensor (1, n_mels, time_frames)
```

### 3. Model Inference Phase

```
Features: (1, 80, 251)  # Example shape
    ↓
ModelAdapter.adapt_input()
    ↓
Reshape to model's expected input: (1, 1, 80, 251)
    ↓
Move to device (GPU or CPU)
    ↓
model.forward(x)
    ↓
Raw output: (1, 2)  # Logits for [Real, Fake]
```

### 4. Post-Processing Phase

```
Raw output: tensor([[-0.5, 2.3]])
    ↓
Apply softmax: [0.06, 0.94]
    ↓
Get predicted class: argmax → 1 (Fake)
    ↓
Get confidence: 0.94 → 94%
    ↓
Map to label: LABEL_MAP[1] → "Fake"
    ↓
Return: {"label": "Fake", "confidence": 94.0}
```

### 5. Response Phase

```
Result dict
    ↓
Render result.html template
    ↓
Display verdict with confidence bar
    ↓
Provide audio playback
    ↓
Show download option
```

---

## 🧩 Component Responsibilities

### `app.py` — Web Server
- **Purpose:** HTTP request handling and routing
- **Responsibilities:**
  - Serve upload page (`/`)
  - Handle file uploads (`/predict`)
  - Serve uploaded files (`/uploads/<filename>`)
  - Health check endpoint (`/health`)
- **Dependencies:** Flask, config, model loader, inference engine

### `config.py` — Configuration
- **Purpose:** Central configuration hub
- **Responsibilities:**
  - Define all tunable parameters
  - Audio settings (sample rate, duration, mel params)
  - Flask settings (upload limits, allowed extensions)
  - Model settings (label map, threshold)
- **Dependencies:** None (pure configuration)

### `model/model.py` — Model Architecture
- **Purpose:** Define the neural network architecture
- **Responsibilities:**
  - Define model class (user-customizable)
  - Provide `build_model()` factory function
- **Dependencies:** PyTorch
- **User Action:** Replace with their own architecture

### `model/load_model.py` — Model Loader
- **Purpose:** Load trained weights onto the correct device
- **Responsibilities:**
  - Detect available device (CUDA/CPU)
  - Load model weights (full model or state_dict)
  - Handle checkpoint formats
  - Set model to eval mode
- **Dependencies:** PyTorch, config, model.py
- **User Action:** Enable correct loading method (Case A or B)

### `utils/audio_processing.py` — Audio Pipeline
- **Purpose:** Transform raw audio files into model-ready features
- **Responsibilities:**
  - Load audio from disk
  - Convert to mono
  - Resample to target sample rate
  - Pad/trim to fixed length
  - Extract features (mel spec, waveform, MFCC)
- **Dependencies:** torchaudio, config
- **User Action:** Select correct feature extraction method

### `utils/model_adapter.py` — Input/Output Bridge
- **Purpose:** Adapt features to model's expected format
- **Responsibilities:**
  - Reshape tensors to match model input
  - Move tensors to correct device
  - Run model forward pass safely
  - Return raw model output
- **Dependencies:** PyTorch, model loader
- **User Action:** Adjust `adapt_input()` for their model's shape

### `utils/inference.py` — Inference Orchestrator
- **Purpose:** Coordinate the full prediction pipeline
- **Responsibilities:**
  - Call audio processing
  - Call model adapter
  - Interpret model output (logits → label + confidence)
  - Handle errors gracefully
- **Dependencies:** audio_processing, model_adapter, config
- **User Action:** Adjust `interpret_output()` for their model's output format

---

## 🔌 Extension Points

The system is designed with clear extension points for customization:

### 1. Custom Feature Extraction
**File:** `utils/audio_processing.py`
**Function:** `preprocess_audio()`

Add your own feature extractor:
```python
def extract_lfcc(waveform: torch.Tensor) -> torch.Tensor:
    # Your LFCC implementation
    return lfcc_features

# Then in preprocess_audio():
features = extract_lfcc(waveform)
```

### 2. Custom Model Architecture
**File:** `model/model.py`
**Class:** `AntiSpoofModel`

Replace with any PyTorch model:
```python
import torchvision.models as models

def build_model(**kwargs):
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(512, 2)  # Binary classification
    return model
```

### 3. Custom Output Interpretation
**File:** `utils/inference.py`
**Function:** `interpret_output()`

Handle different output formats:
```python
def interpret_output(raw_output: torch.Tensor) -> Dict:
    # Your custom logic
    if raw_output.dim() == 3:  # Sequence output
        output = raw_output.mean(dim=1)  # Average over time
    # ... rest of logic
```

### 4. Custom Input Reshaping
**File:** `utils/model_adapter.py`
**Method:** `ModelAdapter.adapt_input()`

Adjust tensor shapes:
```python
def adapt_input(self, features: torch.Tensor) -> torch.Tensor:
    # Your custom reshaping
    x = features.permute(0, 2, 1)  # Swap dimensions
    x = x.unsqueeze(1)  # Add channel
    return x.to(self.device)
```

---

## 🛡️ Error Handling Strategy

The system uses a layered error handling approach:

### Layer 1: Input Validation (Flask)
- File extension check
- File size limit
- Model availability check

### Layer 2: Audio Processing
- Catch corrupt/unsupported files
- Raise `ValueError` with user-friendly message

### Layer 3: Model Inference
- Catch shape mismatches
- Catch CUDA errors
- Raise `RuntimeError` with debug info

### Layer 4: Output Interpretation
- Handle unexpected output shapes
- Fallback to "Unknown" label
- Log warnings for debugging

### Layer 5: Flask Error Pages
- Render errors on the upload page
- Preserve user context (no redirect)
- Show actionable error messages

---

## ⚡ Performance Considerations

### Model Loading
- **Strategy:** Load once at startup, reuse for all requests
- **Why:** Loading weights is expensive (100ms–2s)
- **Trade-off:** Memory usage vs. latency

### Audio Processing
- **Bottleneck:** Feature extraction (mel spectrogram)
- **Optimization:** Use GPU if available (torchaudio supports CUDA)
- **Typical time:** 50-200ms per file

### Model Inference
- **Bottleneck:** Forward pass
- **Optimization:** Use GPU, TorchScript, or ONNX
- **Typical time:** 10-100ms per file (depends on model size)

### Total Latency
- **Target:** < 500ms end-to-end
- **Breakdown:**
  - File upload: 10-50ms
  - Audio processing: 50-200ms
  - Model inference: 10-100ms
  - Response rendering: 10-50ms

---

## 🔒 Security Features

1. **UUID Filenames** — Prevents path traversal attacks
2. **Extension Whitelist** — Only allow audio formats
3. **File Size Limit** — Prevent DoS via large uploads
4. **No Code Execution** — Audio files are never executed
5. **Temporary Storage** — Uploads can be auto-deleted
6. **Secret Key** — Flask session security (change in production)

---

## 🧪 Testing Strategy

### Unit Tests (Recommended)
- Test each component in isolation
- Mock dependencies
- Cover edge cases

### Integration Tests
- Test full pipeline with sample audio
- Verify output format
- Check error handling

### Robustness Tests
- Test with noisy audio
- Test with different sample rates
- Test with very short/long audio

---

## 📈 Scalability

### Current Limitations
- Single-threaded Flask dev server
- Synchronous request handling
- No request queuing

### Production Scaling
- Use Gunicorn/Waitress with multiple workers
- Add Redis queue for async processing
- Deploy behind nginx reverse proxy
- Use load balancer for multiple instances

---

## 🔮 Future Enhancements

Potential improvements:
- [ ] Batch processing (multiple files at once)
- [ ] Real-time audio streaming
- [ ] Model ensemble support
- [ ] Explainability (attention maps, saliency)
- [ ] User authentication
- [ ] Database for result history
- [ ] REST API mode
- [ ] WebSocket for live updates

---

This architecture provides a solid foundation for audio anti-spoofing while remaining flexible enough to adapt to any model or use case.
