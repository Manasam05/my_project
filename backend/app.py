# ----------------------------------------------
# ThyroDetect Backend (Flask App with Firebase Auth + Ollama Chatbot)
# Enhanced: Save assessments to Firebase + Analytics (Chart.js data)
# ----------------------------------------------
from flask import Flask, render_template, request, redirect, url_for, session, flash,jsonify
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os
from werkzeug.utils import secure_filename
import pyrebase
from flask_socketio import SocketIO, emit
import ollama
import ssl, certifi
import json
from datetime import datetime, timedelta
import statistics

# ----------------------------------------------
# Flask App Configuration
# ----------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # backend folder
TEMPLATE_DIR = os.path.abspath(os.path.join(BASE_DIR, '../templates'))
STATIC_DIR = os.path.abspath(os.path.join(BASE_DIR, '../static'))

app = Flask(
    __name__,
    template_folder=TEMPLATE_DIR,
    static_folder=STATIC_DIR
)
app.secret_key = "your_super_secret_key"

ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

# ----------------------------------------------
# Firebase Configuration
# ----------------------------------------------
firebaseConfig = {
    "apiKey": "AIzaSyA-3o3ZuuThhXcXaIDzEbtEu5SxDu7Va1k",
    "authDomain": "thyrodetect.firebaseapp.com",
    "databaseURL": "https://thyrodetect-default-rtdb.firebaseio.com",
    "projectId": "thyrodetect",
    "storageBucket": "thyrodetect.firebasestorage.app",
    "messagingSenderId": "203041892871",
    "appId": "1:203041892871:web:5f2f7c97005e4fdfcc18a2",
    "measurementId": "G-EKQ7BK0B8K"
}

firebase = pyrebase.initialize_app(firebaseConfig)
auth = firebase.auth()
db = firebase.database()

# ----------------------------------------------
# Load Model and Feature Columns
# ----------------------------------------------
MODEL_PATH = os.path.join(BASE_DIR, '../model/rf_symptom_model.joblib')
rf_model = joblib.load(MODEL_PATH)

try:
    feature_columns = list(rf_model.feature_names_in_)
except AttributeError:
    feature_columns = [
        'age', 'height_cm', 'weight_kg', 'fatigue', 'weight_gain', 'hair_loss',
        'cold_sensitivity', 'constipation', 'sleepiness', 'swollen_neck',
        'mood_swings', 'TSH', 'T3', 'T4', 'bmi', 'gender_Female', 'gender_Male'
    ]
# CNN Model (Image)
CNN_MODEL_PATH = os.path.join(BASE_DIR, "../model/thyroid_cnn.h5")
cnn_model = load_model(CNN_MODEL_PATH)
# ----------------------------------------------
# Helper: Prepare Input
# ----------------------------------------------
def prepare_input(form):
    d = {
        'age': int(form.get('age', 30)),
        'height_cm': float(form.get('height_cm', 165)),
        'weight_kg': float(form.get('weight_kg', 65)),
        'fatigue': 1 if form.get('fatigue') == 'on' else 0,
        'weight_gain': 1 if form.get('weight_gain') == 'on' else 0,
        'hair_loss': 1 if form.get('hair_loss') == 'on' else 0,
        'cold_sensitivity': 1 if form.get('cold_sensitivity') == 'on' else 0,
        'constipation': 1 if form.get('constipation') == 'on' else 0,
        'sleepiness': 1 if form.get('sleepiness') == 'on' else 0,
        'swollen_neck': 1 if form.get('swollen_neck') == 'on' else 0,
        'mood_swings': 1 if form.get('mood_swings') == 'on' else 0,
        'TSH': float(form.get('TSH') or 0.0),
        'T3': float(form.get('T3') or 0.0),
        'T4': float(form.get('T4') or 0.0),
    }
    d['bmi'] = d['weight_kg'] / ((d['height_cm'] / 100) ** 2) if d['height_cm'] > 0 else 0.0
    gender = form.get('gender', 'Male')
    d['gender_Female'] = 1 if gender == 'Female' else 0
    d['gender_Male'] = 1 if gender == 'Male' else 0
    df = pd.DataFrame([d])

    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    return df[feature_columns]
def predict_cnn(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    prediction = cnn_model.predict(img_array)
    predicted_class = int(prediction.argmax())
    confidence = float(np.max(prediction))
    return predicted_class, confidence

# ----------------------------------------------
# Utility: user key for Firebase path
# ----------------------------------------------
def _user_key():
    """
    Return a safe key for storing per-user data in Firebase.
    If user logged in, use email (replace characters not allowed in keys).
    Otherwise return 'anonymous'.
    """
    user = session.get('user')
    if not user:
        return "anonymous"
    # replace problematic chars (., @) with safe characters
    return user.replace('.', ',').replace('@', '_at_')

# ----------------------------------------------
# Utility: save assessment to Firebase
# ----------------------------------------------
def save_assessment_to_firebase(user_key: str, assessment: dict):
    """
    assessment: dict with fields like prediction, probability, risk, symptoms (list),
                diet (list), exercise (list), bmi, age, timestamp (ISO)
    """
    try:
        # push under assessments/<user_key>/
        db.child("assessments").child(user_key).push(assessment)
    except Exception as e:
        # don't break the app if saving fails; log to console
        print("Failed to save assessment to Firebase:", e)

# ----------------------------------------------
# Firebase Auth Routes
# ----------------------------------------------
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        try:
            auth.create_user_with_email_and_password(email, password)
            flash('Account created successfully! Please log in.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            flash('Signup failed: ' + str(e), 'danger')
            return redirect(url_for('signup'))
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        try:
            user = auth.sign_in_with_email_and_password(email, password)
            session['user'] = email
            flash('Logged in successfully!', 'success')
            return redirect(url_for('index'))
        except Exception as e:
            flash('Login failed: ' + str(e), 'danger')
            return redirect(url_for('login'))
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form.get('email')
        try:
            auth.send_password_reset_email(email)
            flash("Password reset email sent! Check your inbox.", "success")
            return redirect(url_for('login'))
        except Exception as e:
            flash(f"Failed to send reset email: {e}", "danger")
            return redirect(url_for('forgot_password'))
    return render_template('forgot_password.html')

# ----------------------------------------------
# Main Pages
# ----------------------------------------------
@app.route('/')
def index():
    return render_template('index.html', user=session.get('user'))

@app.route('/about')
def about():
    return render_template('about.html', user=session.get('user'))
# ----------------------------------------------
# Image Upload + CNN Prediction
# ----------------------------------------------
@app.route('/upload_image')
def upload_image_page():
    return render_template("image_upload.html", user=session.get('user'))
CLASS_MAP = {
0: "Normal",
1: "Hypothyroid",
2: "Hyperthyroid"
}
@app.route('/cnn_predict', methods=['POST'])
def cnn_predict_route():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    if file.filename == "":
        return jsonify({"error": "No filename"}), 400
    temp_path = os.path.join("temp_uploaded_image.jpg")
    file.save(temp_path)
    try:
        predicted_class, confidence = predict_cnn(temp_path)
        assessment = {
            "image_prediction": predicted_class,
            "confidence": round(confidence*100,2),
            "timestamp": datetime.utcnow().isoformat()
        }
        # You might want to save the assessment or do something with it here
        return jsonify({
    "predicted_class": CLASS_MAP.get(predicted_class, "Unknown"),
    "confidence": round(confidence * 100, 2)
})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
# ----------------------------------------------
# Symptoms Route → Prediction + Save + Result
# ----------------------------------------------
@app.route('/symptoms', methods=['GET', 'POST'])
def symptoms():
    user = session.get('user')

    if request.method == 'POST':

        # Map form checkbox names → user-friendly names
        symptom_map = {
            "fatigue": "Fatigue",
            "weight_gain": "Weight Gain",
            "hair_loss": "Hair Loss",
            "cold_sensitivity": "Cold Sensitivity",
            "constipation": "Constipation",
            "sleepiness": "Sleepiness",
            "swollen_neck": "Swollen Neck",
            "mood_swings": "Mood Swings"
        }

        selected_symptoms = [
            label for key, label in symptom_map.items()
            if request.form.get(key) == "on"
        ]

        # ML Prediction
        df_input = prepare_input(request.form)
        pred = int(rf_model.predict(df_input)[0])
        prob = float(rf_model.predict_proba(df_input)[0][1])
        risk = 'High' if prob > 0.7 else ('Moderate' if prob > 0.4 else 'Low')

        # Diet Suggestions
        diet_map = {
            "Fatigue": ["Iron-rich foods", "Bananas", "Spinach", "Oats"],
            "Weight Gain": ["Low-calorie meals", "High-fiber vegetables", "Green tea"],
            "Hair Loss": ["Eggs", "Nuts", "Omega-3 fish", "Leafy greens"],
            "Cold Sensitivity": ["Warm soups", "Ginger tea", "Protein-rich foods"],
            "Constipation": ["Warm water", "Fruits", "Whole grains"],
            "Sleepiness": ["B-complex foods", "Light meals"],
            "Swollen Neck": ["Turmeric", "Anti-inflammatory foods"],
            "Mood Swings": ["Dark chocolate", "Magnesium-rich foods", "Omega-3 foods"]
        }

        diet_reco = list({food for s in selected_symptoms for food in diet_map.get(s, [])})

        # Exercise Suggestions
        exercise_map = {
            "Fatigue": ["Light walking", "Deep breathing", "Gentle yoga"],
            "Weight Gain": ["Jogging", "Skipping", "Cardio"],
            "Hair Loss": ["Stress-free yoga", "Breathing exercises"],
            "Cold Sensitivity": ["Warm-up exercises", "Sun walk"],
            "Constipation": ["Stretching", "Yoga stomach poses"],
            "Sleepiness": ["Morning walk", "Sunlight exposure"],
            "Swollen Neck": ["Neck rotations (gentle)", "Shoulder rolls"],
            "Mood Swings": ["Meditation", "Yoga", "Breathing"]
        }

        exercise_reco = list({ex for s in selected_symptoms for ex in exercise_map.get(s, [])})

        # Build assessment record
        assessment = {
            "prediction": int(pred),
            "probability": float(round(prob * 100, 2)),  # store percent
            "risk": risk,
            "symptoms": selected_symptoms,
            "diet": diet_reco,
            "exercise": exercise_reco,
            "bmi": float(round(float(df_input['bmi'].iloc[0]), 2)) if 'bmi' in df_input.columns else None,
            "age": int(df_input['age'].iloc[0]) if 'age' in df_input.columns else None,
            "timestamp": datetime.utcnow().isoformat()  # UTC ISO timestamp
        }

        # Save to Firebase under user key (or anonymous)
        user_key = _user_key()
        save_assessment_to_firebase(user_key, assessment)

        # Render result (also link to analytics page)
        return render_template(
            'result.html',
            prediction=pred,
            probability=round(prob * 100, 2),
            risk=risk,
            selected_symptoms=selected_symptoms,
            diet_recommendations=diet_reco,
            exercise_recommendations=exercise_reco,
            user=user
        )

    return render_template('symptoms.html', user=user)

# ----------------------------------------------
# Analytics Route (Chart.js data + weekly comparisons)
# ----------------------------------------------
@app.route('/analytics')
def analytics():
    user_key = _user_key()

    # default empty arrays
    labels = []
    avg_probs = []
    counts = []
    current_week_avg = None
    prev_week_avg = None
    change_pct = None

    try:
        raw = db.child("assessments").child(user_key).get().val()
    except Exception as e:
        raw = None
        print("Failed to fetch assessments:", e)

    # If raw is dict of entries, convert to list of dicts
    entries = []
    if raw:
        if isinstance(raw, dict):
            for k, v in raw.items():
                # ensure v has timestamp
                if isinstance(v, dict) and 'timestamp' in v:
                    entries.append(v)
        elif isinstance(raw, list):
            # sometimes pyrebase returns list-like
            entries = [r for r in raw if r and isinstance(r, dict) and 'timestamp' in r]

    # filter entries from last 14 days
    now = datetime.utcnow()
    earliest = now - timedelta(days=13)  # inclusive last 14 days
    daily_map = {}  # date_str -> list of probs
    count_map = {}  # date_str -> count

    for rec in entries:
        ts = rec.get('timestamp')
        prob = rec.get('probability')
        try:
            # parse ISO timestamp; tolerate missing timezone
            dt = datetime.fromisoformat(ts)
        except Exception:
            # skip if cannot parse
            continue
        if dt < earliest:
            continue
        date_label = dt.strftime("%Y-%m-%d")
        if date_label not in daily_map:
            daily_map[date_label] = []
            count_map[date_label] = 0
        # ensure prob is numeric
        try:
            p = float(prob)
        except Exception:
            p = None
        if p is not None:
            daily_map[date_label].append(p)
        count_map[date_label] += 1

    # Build a sorted list of last 14 days labels (even if no data for some days)
    labels_list = []
    probs_list = []
    counts_list = []
    for i in range(14):
        d = earliest + timedelta(days=i)
        label = d.strftime("%Y-%m-%d")
        labels_list.append(label)
        probs = daily_map.get(label, [])
        counts_list.append(count_map.get(label, 0))
        if probs:
            avg = round(statistics.mean(probs), 2)
        else:
            avg = 0.0
        probs_list.append(avg)

    labels = labels_list
    avg_probs = probs_list
    counts = counts_list

    # Weekly comparisons:
    # define current week as last 7 days, previous week as 7 days before that
    week_now_start = now - timedelta(days=6)
    prev_week_start = now - timedelta(days=13)
    # collect probs for weeks
    current_week_probs = []
    prev_week_probs = []

    for rec in entries:
        ts = rec.get('timestamp')
        prob = rec.get('probability')
        try:
            dt = datetime.fromisoformat(ts)
        except Exception:
            continue
        try:
            p = float(prob)
        except Exception:
            continue
        if dt >= week_now_start:
            current_week_probs.append(p)
        elif prev_week_start <= dt < week_now_start:
            prev_week_probs.append(p)

    def avg_safe(lst):
        return round(statistics.mean(lst), 2) if lst else 0.0

    current_week_avg = avg_safe(current_week_probs)
    prev_week_avg = avg_safe(prev_week_probs)

    # percent change from prev_week_avg -> current_week_avg
    if prev_week_avg == 0.0:
        # avoid divide by zero; if both zero, change_pct = 0
        if current_week_avg == 0.0:
            change_pct = 0.0
        else:
            change_pct = 100.0  # from 0 to some value = 100% increase (informal)
    else:
        change_pct = round(((current_week_avg - prev_week_avg) / prev_week_avg) * 100.0, 2)

    # Pass JSON strings for Chart.js consumption
    labels_json = json.dumps(labels)
    probs_json = json.dumps(avg_probs)
    counts_json = json.dumps(counts)

    return render_template(
        'analytics.html',
        labels_json=labels_json,
        probs_json=probs_json,
        counts_json=counts_json,
        current_week_avg=current_week_avg,
        prev_week_avg=prev_week_avg,
        change_pct=change_pct,
        user=session.get('user')
    )

# ----------------------------------------------
# Contact Page
# ----------------------------------------------
@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form.get('name')
        message = request.form.get('message')
        return render_template('contact.html', submitted=True, name=name)
    return render_template('contact.html', submitted=False)

# ----------------------------------------------
# Chatbot (Ollama + Phi3)
# ----------------------------------------------
socketio = SocketIO(app, cors_allowed_origins="*")

@app.route('/chatbot')
def chatbot():
    return render_template('chatbot.html', user=session.get('user'))

def get_ai_reply(message):
    try:
        response = ollama.chat(
            model="phi3",
            messages=[
                {"role": "system", "content": "You are ThyroCare Assistant, a friendly thyroid health companion."},
                {"role": "user", "content": message}
            ]
        )
        return response['message']['content'] if 'message' in response else str(response)
    except Exception as e:
        return f"Error: {e}"

@socketio.on("user_message")
def handle_user_message(data):
    user_msg = data.get("message", "") if isinstance(data, dict) else str(data)
    reply = get_ai_reply(user_msg)
    emit("bot_reply", reply)

# ----------------------------------------------
# Run App
# ----------------------------------------------
if __name__ == '__main__':
    socketio.run(app, host='127.0.0.1', port=5000, debug=True)