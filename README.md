<div align="center">
    <img src="https://cdn.discordapp.com/emojis/1008463103324848268.gif" width="50"/>
  <h1>Diagnosica</h1>
    A medical image diagnosis assistant focused on brain tumor detection using deep learning.  <br>
    https://www.diagnosica.ayaanshaikh.ca<br>
    <sub>Built using Python, TensorFlow & Keras</sub>
   <br><br>
The project combines machine learning, backend infrastructure, and modern web deployment to deliver a complete end-to-end diagnostic system.
</div>

---

## Live Architecture

Frontend:
https://diagnosica.ayaanshaikh.ca

API Endpoint:
https://brainapi.ayaanshaikh.ca/predict

```
User Upload
     ↓
Frontend (Vercel)
     ↓
Flask API (Gunicorn + Nginx)
     ↓
TensorFlow CNN Model
     ↓
Prediction Response
```

---

## Features

- Brain tumor detection using MRI scans-
- Deep learning convolutional neural network (CNN)
- Real-time predictions through a REST API
- Drag-and-drop image upload interface
- Confidence score for predictions
- Fully deployed production backend

---

## Tech Stack

### Machine Learning

* TensorFlow
* Keras
* NumPy
* Pillow

### Backend

* Python
* Flask
* Gunicorn
* Nginx

### Infrastructure

* Linux VPS
* Systemd service management
* Cloudflare DNS
* HTTPS via Certbot

### Frontend

* HTML
* CSS
* JavaScript
* Deployed on Vercel

---

## Model Overview

The brain tumor detection model is a convolutional neural network trained on labeled MRI images.

Architecture:

```
Conv2D (32 filters)
MaxPooling

Conv2D (64 filters)
MaxPooling

Conv2D (128 filters)
MaxPooling

Flatten
Dropout

Dense (128)
Dense (1 sigmoid)
```

The model outputs a probability score representing the likelihood that a tumor is present.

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
  "tumor": true
}
```

Prediction logic:

* `tumor = true` if prediction ≥ 0.5
* `tumor = false` if prediction < 0.5

---

## Local Development

Clone the repository:

```
git clone https://github.com/YOUR_USERNAME/diagnosica.git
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
http://localhost:5000
```

---

## Training the Model

To retrain the CNN:

```
python train_model.py
```

The trained model will be saved to:

```
model/brain_tumor_model.h5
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
Nginx Reverse Proxy
↓
VPS
```

Frontend is deployed using Vercel.

---

## Project Structure

```
diagnosica
│
├── backend
│   └── app.py
│
├── frontend
│
├── dataset
│
├── model
│   └── brain_tumor_model.h5
│
├── train_model.py
└── requirements.txt
```

---

## Disclaimer

This project is intended for educational and demonstration purposes only. It is not a medical diagnostic tool and should not be used for clinical decisions.
