import os
import cv2
import numpy as np
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS

from model import AgeGenderCNN

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "age_gender_model.pth")

model = AgeGenderCNN().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# Same face detector and settings as predict_webcam.py
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def crop_face(img_bgr):
    """Return (cropped_face, found). Crops the largest face with a 10% margin.
    If no face is detected, returns the whole image so the API still answers."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    if len(faces) == 0:
        return img_bgr, False

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = int(0.1 * w)
    x1, y1 = max(0, x - m), max(0, y - m)
    x2, y2 = min(img_bgr.shape[1], x + w + m), min(img_bgr.shape[0], y + h + m)
    return img_bgr[y1:y2, x1:x2], True


@app.post("/predict")
def predict():
    file = request.files.get("photo")
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR) if file else None
    if img is None:
        return jsonify(error="Invalid or missing image"), 400

    face, face_found = crop_face(img)

    face = cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2RGB), (128, 128))
    x = torch.from_numpy(face).permute(2, 0, 1).float().div(255).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        age, gender = model(x)

    # Verify this mapping matches your training labels
    return jsonify(
        age=round(age.item(), 1),
        gender="Male" if gender.argmax(dim=1).item() == 0 else "Female",
        face_detected=face_found,
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Maximum image size is 10 MB"), 413


@app.errorhandler(500)
def server_error(_):
    return jsonify(error="Server error, check the Flask terminal"), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)