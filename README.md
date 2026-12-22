<div align="center">
    <img src="https://cdn.discordapp.com/emojis/1008463103324848268.gif" width="50"/>
  <h1>Diagnosica</h1>
    A medical image diagnosis assistant focused on brain tumor detection using deep learning.  <br>
    https://diagnosica.ayaanshaikh.ca<br>
    <sub>Built using Python, TensorFlow & Keras</sub>
   <br><br>
The project combines machine learning, backend infrastructure, and modern web deployment to deliver a complete end-to-end diagnostic system.
</div>

---

## Live Architecture

Frontend:
https://diagnosica.ayaanshaikh.ca

```
User Upload
     ↓
Frontend (Vercel)
     ↓
Flask API (Gunicorn + Caddy)
     ↓
TensorFlow Model (MobileNetV2)
     ↓
Prediction Response
```

---

## Features

- Brain tumor detection using MRI scans
- Transfer learning from a pretrained MobileNetV2
- Real-time predictions through a REST API
- Drag-and-drop image upload interface
- Score from 0 to 1 for each scan
- Heatmap of the areas that raised the score
- Reports an error when the model is unreachable, never a made-up result

---

## Tech Stack

### Machine Learning

* TensorFlow
* Keras
* NumPy
* Pillow
* SciPy

### Backend

* Python
* Flask
* Gunicorn
* Caddy

### Frontend

* Next.js (static export)
* TypeScript
* Tailwind CSS
* Deployed on Vercel

---

## Model Overview

Each scan is cropped to the brain, padded to a square and resized to 224x224. A frozen MobileNetV2 (pretrained on ImageNet, cut at `block_13_expand_relu`) turns it into features, and a class-balanced logistic regression layer outputs the tumor score.

### Accuracy

5-fold cross-validation on the 253 images in `dataset/`. Only about 200 are distinct, so copies of a scan are always kept in the same fold.

| Model | Accuracy | Sensitivity | Specificity | AUC |
| --- | --- | --- | --- | --- |
| Previous CNN, trained from scratch (1 run) | 75.9% | 85.8% | 60.2% | 0.835 |
| Current (mean of 3 runs) | 88.5% | 89.5% | 87.1% | 0.949 |

Sensitivity is the share of tumor scans caught. Specificity is the share of healthy scans correctly cleared.

These numbers have limits: the dataset is small, has no patient IDs, and the model has not been tested on scans from any other source. Expect lower accuracy on new scans. The score is not a calibrated probability, and the model gives an answer for any image, including ones that are not brain MRIs.

---

## API Usage

Endpoint:

```
POST /predict
```

Example request:

```
curl -X POST https://brainapi.ayaanshaikh.ca/predict \
-F "file=@brain_mri.jpg"
```

Example response:

```
{
  "prediction": 0.65,
  "tumor": true,
  "heatmap": "data:image/png;base64,..."
}
```

Prediction logic:

* `tumor = true` if prediction ≥ 0.5
* `tumor = false` if prediction < 0.5

`heatmap` is a transparent image with the same shape as the upload. Red marks the areas that raised the score more than on a typical scan (see `backend/heatmap.py`). It shows what influenced the model, not where a tumor begins and ends.

---

## Local Development

Clone the repository:

```
git clone https://github.com/ayaans16/diagnosica.git
cd diagnosica
```

Create a virtual environment:

```
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```
pip install -r requirements.txt
```

Run the backend:

```
python backend/app.py
```

The API will run at:

```
http://127.0.0.1:5001
```

In a second terminal, run the frontend (needs Node 20.9 or later). It forwards `/predict` to the local API:

```
cd frontend
npm install
npm run dev
```

Then open:

```
http://localhost:3000
```

---

## Training the Model

To retrain the model and re-measure its accuracy:

```
python train_model.py
```

The first run downloads the MobileNetV2 weights (about 9 MB). The model and its metrics are saved to:

```
backend/model/brain_tumor_model.keras
backend/model/metrics.json
backend/model/typical_evidence.npy
```

## Tests

```
python -m unittest discover tests
```

---

## Deployment

Backend deployment stack:

```
Flask
↓
Gunicorn
↓
Systemd Service
↓
Caddy Reverse Proxy (Docker)
↓
VPS
```

Frontend is built and deployed by Vercel, using the commands in `vercel.json`. `vercel.json` forwards `/predict` to the backend at `brainapi.ayaanshaikh.ca`, so that domain must resolve to the VPS.

---

## Project Structure

```
diagnosica
├── backend
│   ├── app.py            Flask API
│   ├── heatmap.py        Which areas raised the score
│   ├── preprocess.py     Image preparation shared by training and the API
│   └── model             Trained model and its metrics
├── dataset               MRI images, in yes/ and no/
├── frontend
│   ├── app               Page, layout and theme
│   ├── components        Upload and result UI
│   └── public            Sample scans
├── tests
├── train_model.py
├── requirements.txt
└── vercel.json
```

---

## Disclaimer

This project is intended for educational and demonstration purposes only. It is not a medical diagnostic tool and should not be used for clinical decisions.
