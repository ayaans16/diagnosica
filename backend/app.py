import sys
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.models import load_model

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))  # so `gunicorn backend.app:app` works too
from preprocess import load_scan, to_batch  # noqa: E402

MODEL_PATH = BACKEND_DIR / "model" / "brain_tumor_model.keras"
THRESHOLD = 0.5

# Also serves the frontend, so the whole app runs locally from one command.
app = Flask(__name__, static_folder=str(BACKEND_DIR.parent / "frontend"), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
CORS(app)

model = load_model(MODEL_PATH)


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Image is larger than 10 MB"}), 413


@app.post("/predict")
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    # Only a bad image is the caller's fault; model errors should surface as a 500.
    try:
        scan = load_scan(request.files["file"].stream)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return jsonify({"error": "Invalid image"}), 400

    prediction = float(model.predict(to_batch([scan]), verbose=0)[0][0])
    return jsonify({"prediction": prediction, "tumor": prediction >= THRESHOLD})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001)  # macOS AirPlay uses 5000
