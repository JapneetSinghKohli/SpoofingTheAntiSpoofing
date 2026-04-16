# 📦 Model Formats Guide

Complete guide to all supported model formats and how to use them with the anti-spoofing app.

---

## 🎯 Supported Formats Overview

The app automatically detects and loads models in these formats:

| Format | Extension | Use Case | Auto-Detected Names |
|--------|-----------|----------|---------------------|
| **PyTorch Standard** | `.pth`, `.pt` | Most common PyTorch format | `weights.pth`, `model.pth` |
| **PyTorch Binary** | `.bin` | Hugging Face models | `pytorch_model.bin`, `model.bin` |
| **SafeTensors** | `.safetensors` | Safer, faster alternative | `model.safetensors` |
| **Lightning Checkpoint** | `.ckpt` | PyTorch Lightning | `checkpoint.ckpt`, `last.ckpt` |

---

## 1️⃣ PyTorch Standard Format (.pth / .pt)

### What is it?
The default PyTorch serialization format using Python's pickle.

### When to use?
- Standard PyTorch training
- Most tutorials and examples
- Quick prototyping

### How to save?

**Option A: Save full model**
```python
import torch

# Save entire model object
torch.save(model, "model/weights.pth")
```

**Option B: Save state dict (Recommended)**
```python
# Save only the weights
torch.save(model.state_dict(), "model/weights.pth")
```

**Option C: Save checkpoint with metadata**
```python
# Save weights + training info
torch.save({
    'model': model.state_dict(),
    'epoch': epoch,
    'optimizer': optimizer.state_dict(),
    'loss': loss,
}, "model/weights.pth")
```

### How to load in the app?
Just place the file as:
- `model/weights.pth` ✓
- `model/model.pth` ✓
- `model/weights.pt` ✓

The app automatically detects and loads it!

### Pros:
✓ Standard PyTorch format
✓ Widely supported
✓ Can save full model or state dict

### Cons:
✗ Uses pickle (potential security risk)
✗ Larger file size
✗ Slower loading

---

## 2️⃣ PyTorch Binary Format (.bin)

### What is it?
Same as `.pth` but with `.bin` extension. Commonly used by Hugging Face models.

### When to use?
- Hugging Face model hub
- Compatibility with transformers library
- Following Hugging Face conventions

### How to save?

```python
import torch

# Same as .pth, just different extension
torch.save(model.state_dict(), "model/pytorch_model.bin")
```

### How to load in the app?
Place the file as:
- `model/pytorch_model.bin` ✓ (Hugging Face standard)
- `model/weights.bin` ✓
- `model/model.bin` ✓

### Pros:
✓ Compatible with Hugging Face ecosystem
✓ Same as .pth format

### Cons:
✗ Same as .pth (pickle-based)

---

## 3️⃣ SafeTensors Format (.safetensors)

### What is it?
A new, safer format developed by Hugging Face that doesn't use pickle.

### When to use?
- **Production deployments** (safer)
- **Large models** (faster loading)
- **Security-critical applications**
- Sharing models publicly

### Installation Required:
```bash
pip install safetensors
```

### How to save?

```python
from safetensors.torch import save_file

# Save state dict as safetensors
save_file(model.state_dict(), "model/model.safetensors")
```

### How to load in the app?
Place the file as:
- `model/model.safetensors` ✓
- `model/weights.safetensors` ✓

The app automatically detects it (if safetensors is installed).

### Pros:
✓ **Safer** — no arbitrary code execution
✓ **Faster** — optimized loading
✓ **Smaller** — better compression
✓ **Memory efficient** — lazy loading support
✓ **Cross-platform** — works everywhere

### Cons:
✗ Requires additional package
✗ Only saves state dict (not full model)

### Why SafeTensors?

**Security:**
- Pickle can execute arbitrary code when loading
- SafeTensors is just data, no code execution

**Performance:**
- 2-10x faster loading than pickle
- Zero-copy loading on some platforms

**Reliability:**
- No version compatibility issues
- Works across Python versions

---

## 4️⃣ PyTorch Lightning Checkpoint (.ckpt)

### What is it?
Checkpoint format used by PyTorch Lightning framework.

### When to use?
- Training with PyTorch Lightning
- Need to resume training
- Want to save training state

### How to save?

**Automatic (Lightning Trainer):**
```python
from pytorch_lightning import Trainer

trainer = Trainer(
    default_root_dir="model/",
    callbacks=[ModelCheckpoint(filename="model")]
)
trainer.fit(model)
# Saves as: model/model.ckpt
```

**Manual:**
```python
import torch

torch.save({
    'state_dict': model.state_dict(),
    'epoch': epoch,
    'global_step': global_step,
    'optimizer_states': optimizer.state_dict(),
}, "model/checkpoint.ckpt")
```

### How to load in the app?
Place the file as:
- `model/checkpoint.ckpt` ✓
- `model/model.ckpt` ✓
- `model/last.ckpt` ✓

The app automatically extracts the model weights!

### Pros:
✓ Includes training metadata
✓ Can resume training
✓ Lightning ecosystem integration

### Cons:
✗ Larger file size (includes optimizer state)
✗ Lightning-specific format

---

## 🔄 Format Conversion

### Convert .pth to .safetensors

```python
import torch
from safetensors.torch import save_file

# Load PyTorch model
state_dict = torch.load("model/weights.pth", map_location="cpu")

# If it's wrapped in a dict, extract it
if isinstance(state_dict, dict) and "model" in state_dict:
    state_dict = state_dict["model"]

# Save as SafeTensors
save_file(state_dict, "model/model.safetensors")
```

### Convert .ckpt to .pth

```python
import torch

# Load Lightning checkpoint
checkpoint = torch.load("model/checkpoint.ckpt", map_location="cpu")

# Extract state dict
state_dict = checkpoint["state_dict"]

# Remove 'model.' prefix if present
state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}

# Save as standard PyTorch
torch.save(state_dict, "model/weights.pth")
```

### Convert .bin to .safetensors

```python
import torch
from safetensors.torch import save_file

# Load .bin file
state_dict = torch.load("model/pytorch_model.bin", map_location="cpu")

# Save as SafeTensors
save_file(state_dict, "model/model.safetensors")
```

---

## 🎯 Quick Decision Guide

**Choose SafeTensors if:**
- ✓ Deploying to production
- ✓ Sharing models publicly
- ✓ Security is important
- ✓ Want faster loading

**Choose .pth if:**
- ✓ Quick prototyping
- ✓ Following PyTorch tutorials
- ✓ Don't want extra dependencies

**Choose .bin if:**
- ✓ Using Hugging Face models
- ✓ Want HF ecosystem compatibility

**Choose .ckpt if:**
- ✓ Using PyTorch Lightning
- ✓ Need to resume training

---

## 📝 File Naming Conventions

The app searches for files in this order:

1. **Configured path** (from `config.py`)
2. **Standard names:**
   - `weights.pth`, `weights.pt`, `weights.bin`
   - `model.pth`, `model.pt`, `model.bin`
3. **Hugging Face:**
   - `pytorch_model.bin`
4. **SafeTensors:**
   - `model.safetensors`, `weights.safetensors`
5. **Lightning:**
   - `checkpoint.ckpt`, `model.ckpt`, `last.ckpt`

**Recommendation:** Use `weights.pth` or `model.safetensors` for clarity.

---

## 🔍 Troubleshooting

### "No model file found"
**Solution:** Place your model with one of the supported names listed above.

### "SafeTensors not installed"
**Solution:** 
```bash
pip install safetensors
```

### "State dict mismatch"
**Solution:** Ensure `model/model.py` defines the exact architecture used during training.

### "Unexpected keys in state_dict"
**Solution:** The app tries non-strict loading automatically. Check logs for details.

### "Missing keys in state_dict"
**Solution:** Your architecture might be different. Update `model/model.py`.

---

## 🚀 Best Practices

1. **Use SafeTensors for production**
   - Safer and faster
   - Better for deployment

2. **Save state dict, not full model**
   - More portable
   - Smaller file size
   - Better compatibility

3. **Include metadata in filename**
   - `model_epoch50_acc95.pth`
   - `weights_v2_final.safetensors`

4. **Test loading before deployment**
   - Run `python check_setup.py`
   - Verify model loads correctly

5. **Keep backups**
   - Save multiple checkpoints
   - Don't overwrite good models

---

## 📚 Additional Resources

- [PyTorch Saving & Loading](https://pytorch.org/tutorials/beginner/saving_loading_models.html)
- [SafeTensors Documentation](https://huggingface.co/docs/safetensors/index)
- [PyTorch Lightning Checkpoints](https://pytorch-lightning.readthedocs.io/en/stable/common/checkpointing.html)
- [Hugging Face Model Hub](https://huggingface.co/models)

---

## ✅ Summary

The app supports **all major PyTorch model formats** out of the box:

- ✓ `.pth` / `.pt` — Standard PyTorch
- ✓ `.bin` — Hugging Face compatible
- ✓ `.safetensors` — Safe and fast (recommended)
- ✓ `.ckpt` — PyTorch Lightning

Just place your model file in the `model/` directory with any supported name, and the app will automatically find and load it!

**No configuration needed!** 🎉
