import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# Create data folder if not exists
os.makedirs('data', exist_ok=True)
os.makedirs('model', exist_ok=True)

# Generate synthetic data
num_samples = 500
data = {
    'age': np.random.randint(18, 70, num_samples),
    'gender': np.random.choice(['Male', 'Female'], num_samples),
    'fatigue': np.random.choice([0,1], num_samples),
    'weight_gain': np.random.choice([0,1], num_samples),
    'hair_loss': np.random.choice([0,1], num_samples),
    'cold_sensitivity': np.random.choice([0,1], num_samples),
    'constipation': np.random.choice([0,1], num_samples),
    'sleepiness': np.random.choice([0,1], num_samples),
    'swollen_neck': np.random.choice([0,1], num_samples)
}
df = pd.DataFrame(data)

# Rule-based target
def assign_target(row):
    score = row['fatigue'] + row['weight_gain'] + row['hair_loss'] + row['cold_sensitivity'] + row['swollen_neck']
    return 1 if score >= 3 else 0

df['target'] = df.apply(assign_target, axis=1)

# Save CSV
df.to_csv('data/synthetic_thyroid.csv', index=False)
print("Synthetic dataset saved at data/synthetic_thyroid.csv")

# Prepare features
X = pd.get_dummies(df.drop('target', axis=1))
y = df['target']

# Train Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X, y)
joblib.dump(rf_model, 'model/rf_symptom_model.joblib')
print("Random Forest model saved at model/rf_symptom_model.joblib")