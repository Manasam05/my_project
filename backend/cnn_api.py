# cnn_api.py

import os
import sys
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename

# ---------------------------------------
# FIX: Add root directory to import model
# ---------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # backend/
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))       # project root (ThyroDetect/)
sys.path.append(ROOT_DIR)

# Now import predict_image from model folder
from model.cnn_predict import predict_image

# ---------------------------------------
# Flask App
# ---------------------------------------
app = Flask(__name__)

# Folder to save uploaded images
UPLOAD_FOLDER = os.path.join(BASE_DIR, "..", "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/predict_image", methods=["POST"])
def predict_image_api():
    """Handles image upload and CNN prediction"""

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)

    # Predict using CNN model
    label, confidence = predict_image(file_path)

    return jsonify({
        "prediction": label,
        "confidence": f"{confidence}%",
        "file_path": f"/static/uploads/{filename}"
    })


@app.route("/", methods=["GET"])
def home():
    return "CNN Thyroid Image Prediction API is Running!"


if __name__ == "__main__":
    app.run(port=5001, debug=True)