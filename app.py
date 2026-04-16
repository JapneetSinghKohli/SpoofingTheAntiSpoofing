"""
app.py — Flask application entry point.

Startup sequence:
  1. Load model once (expensive) → store in app context
  2. Create AntiSpoofingInference engine
  3. Serve routes: /  (upload page)  /predict  /uploads/<filename>
"""

import os
import uuid
import logging
from pathlib import Path

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    send_from_directory,
    jsonify,
)

from config import (
    UPLOAD_DIR,
    ALLOWED_EXTENSIONS,
    MAX_CONTENT_LENGTH,
    SECRET_KEY,
    DEBUG,
)
from model.load_model import load_model
from utils.inference import AntiSpoofingInference

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG if DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key            = SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"]      = UPLOAD_DIR

# ─────────────────────────────────────────────────────────────────────────────
# MODEL — loaded ONCE at startup, not on every request
# WHY: Loading weights is slow (100ms–2s). Flask's dev server re-uses the
#      process, so loading once is safe and fast.
# ─────────────────────────────────────────────────────────────────────────────
MODEL_LOADED = False
engine: AntiSpoofingInference = None   # type: ignore

try:
    _model     = load_model()
    engine     = AntiSpoofingInference(_model)
    MODEL_LOADED = True
    log.info("✅ Model loaded and ready.")
except FileNotFoundError:
    log.warning(
        "⚠️  weights.pth not found. App will start but predictions will fail. "
        "Place your model at model/weights.pth and restart."
    )
except Exception as exc:
    log.error("❌ Model failed to load: %s", exc, exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    """True if the file extension is in ALLOWED_EXTENSIONS."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def safe_filename(original: str) -> str:
    """
    Generate a UUID-based filename, keeping the original extension.
    WHY UUID: Prevents path traversal attacks and name collisions.
    """
    ext = Path(original).suffix.lower()
    return f"{uuid.uuid4().hex}{ext}"


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    """Landing page — file upload form."""
    return render_template("index.html", model_ready=MODEL_LOADED)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Handle audio upload and run inference.

    Flow:
      1. Validate uploaded file
      2. Save to UPLOAD_DIR with a safe random name
      3. Run inference engine
      4. Render result page
    """
    # ── 1. Validate ──────────────────────────────────────────────────────
    if "audio" not in request.files:
        return render_template("index.html", error="No file part in request.", model_ready=MODEL_LOADED)

    file = request.files["audio"]

    if file.filename == "":
        return render_template("index.html", error="No file selected.", model_ready=MODEL_LOADED)

    if not allowed_file(file.filename):
        return render_template(
            "index.html",
            error=f"Unsupported format. Allowed: {', '.join(ALLOWED_EXTENSIONS).upper()}",
            model_ready=MODEL_LOADED,
        )

    if not MODEL_LOADED:
        return render_template(
            "index.html",
            error="Model weights not found. Place weights.pth in model/ and restart.",
            model_ready=MODEL_LOADED,
        )

    # ── 2. Save file ─────────────────────────────────────────────────────
    filename    = safe_filename(file.filename)
    save_path   = os.path.join(UPLOAD_DIR, filename)
    file.save(save_path)
    log.info("Saved upload: %s", save_path)

    # ── 3. Inference ─────────────────────────────────────────────────────
    try:
        result = engine.predict(save_path)
    except ValueError as e:
        return render_template("index.html", error=str(e), model_ready=MODEL_LOADED)
    except RuntimeError as e:
        return render_template("index.html", error=str(e), model_ready=MODEL_LOADED)

    # ── 4. Render result ─────────────────────────────────────────────────
    return render_template(
        "result.html",
        label      = result["label"],
        confidence = result["confidence"],
        audio_url  = url_for("serve_upload", filename=filename),
        orig_name  = file.filename,
    )


@app.route("/uploads/<path:filename>")
def serve_upload(filename: str):
    """
    Serve uploaded audio files so the browser can play them back.
    WHY separate route: Flask's static/ folder is for app assets,
    not user data. This keeps them separate.
    """
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/health")
def health():
    """Simple JSON health-check endpoint."""
    return jsonify({"status": "ok", "model_loaded": MODEL_LOADED})


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=DEBUG, host="0.0.0.0", port=5000)
