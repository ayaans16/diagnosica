from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from PIL import Image
import io
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)

model = load_model('backend/model/brain_tumor_model.h5')

def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    try:
        img = preprocess_image(request.files['file'].read())
        preds = model.predict(img)
        prediction = float(preds[0][0])

        return jsonify({
            "prediction": prediction,
            "tumor": prediction >= 0.5
        })

    except Exception as e:
        return jsonify({"error": "Invalid image"}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)