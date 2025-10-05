# train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load your dataset
try:
    df = pd.read_csv("sleep.csv")
except FileNotFoundError:
    print("Error: 'sleep.csv' not found. Please make sure the dataset is in the same folder.")
    exit()


# Strip column names and lowercase for consistency
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# --- Handle blood pressure ---
df[['bp_systolic', 'bp_diastolic']] = df['blood_pressure'].str.split('/', expand=True).astype(float)

# --- Standardize and Encode categorical features ---
df['gender'] = df['gender'].map({'Male': 0, 'Female': 1})

# Standardize 'Normal Weight' to 'Normal' before mapping
df['bmi_category'] = df['bmi_category'].replace('Normal Weight', 'Normal')
df['bmi_category'] = df['bmi_category'].map({'Underweight': 0, 'Normal': 1, 'Overweight': 2, 'Obese': 3})

df['sleep_disorder'] = df['sleep_disorder'].map({'None': 0, 'Sleep Apnea': 1, 'Insomnia': 2})

# Drop rows with missing values that may have resulted from mapping
df.dropna(inplace=True)
# Ensure categorical columns are integers after dropping NaNs
df[['gender', 'bmi_category', 'sleep_disorder']] = df[['gender', 'bmi_category', 'sleep_disorder']].astype(int)


# --- Define features and target (REMOVING heart_rate) ---
X = df.drop(columns=['quality_of_sleep', 'person_id', 'blood_pressure', 'occupation', 'heart_rate'])
y = df['quality_of_sleep']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- Save the model AND the updated column order ---
model_data = {
    'model': model,
    'columns': X_train.columns.tolist()
}
joblib.dump(model_data, "sleep_model.joblib")

print("✅ Model updated and saved as 'sleep_model.joblib'")