import sys
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.models import Model, load_model

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))  # so `gunicorn backend.app:app` works too
import heatmap  # noqa: E402
from preprocess import open_image, prepare, to_batch  # noqa: E402

MODEL_DIR = BACKEND_DIR / "model"
THRESHOLD = 0.5

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
CORS(app)

classifier = load_model(MODEL_DIR / "brain_tumor_model.keras")
model = Model(
    classifier.input,
    # outputs[0], not output: newer Keras versions return a list from output.
    [classifier.outputs[0], classifier.get_layer(heatmap.FEATURE_LAYER).output],
)
weights, bias = classifier.layers[-1].get_weights()
typical_evidence = np.load(MODEL_DIR / "typical_evidence.npy")


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Image is larger than 10 MB"}), 413


@app.post("/predict")
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    # Only a bad image is the caller's fault; model errors should surface as a 500.
    try:
        image = open_image(request.files["file"].stream)
        scan = prepare(image)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return jsonify({"error": "Invalid image"}), 400

    scores, features = model.predict(to_batch([scan]), verbose=0)
    prediction = float(scores[0][0])
    cells = heatmap.evidence(features, weights[:, 0], bias)[0] - typical_evidence
    return jsonify({
        "prediction": prediction,
        "tumor": prediction >= THRESHOLD,
        "heatmap": heatmap.render(cells, image),
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001)  # macOS AirPlay uses 5000
