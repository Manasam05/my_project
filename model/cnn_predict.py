# cnn_predict.py
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "thyroid_cnn.h5")

# Load CNN model
model = tf.keras.models.load_model(MODEL_PATH)

CLASS_NAMES = ["benign", "malignant", "normal"]

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_arr = image.img_to_array(img) / 255.0
    img_arr = np.expand_dims(img_arr, axis=0)

    pred = model.predict(img_arr)
    class_index = np.argmax(pred)
    confidence = round(np.max(pred) * 100, 2)

    return CLASS_NAMES[class_index], confidence