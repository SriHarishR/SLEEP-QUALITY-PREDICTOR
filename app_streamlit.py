# app_streamlit.py

import streamlit as st
import pandas as pd
import joblib

# --- Load the trained model and column list ---
try:
    model_data = joblib.load("sleep_model.joblib")
    model = model_data['model']
    training_columns = model_data['columns']
except FileNotFoundError:
    st.error("Model file 'sleep_model.joblib' not found. Please run train_model.py first.")
    st.stop()

# --- Helper Functions ---
def categorize_sleep_quality(score):
    """Converts a numerical score into a qualitative category."""
    if score >= 8:
        return "Good", "Excellent!"
    elif score >= 6:
        return "Average", "Room for improvement."
    else:
        return "Poor", "Needs attention."

def generate_suggestions(inputs, prediction):
    """Generates personalized tips based on user input and prediction."""
    suggestions = []
    
    if prediction <= 6:
        st.warning("Based on your prediction, here are some areas to focus on for better sleep.")

    if inputs['stress_level'] >= 7:
        suggestions.append("High stress is strongly linked to poor sleep. Consider relaxation techniques like meditation, deep breathing, or reading a book before bed.")
        
    if inputs['physical_activity_level'] < 30:
        suggestions.append("Low physical activity can lead to restless nights. Even a 30-minute walk during the day can significantly improve sleep quality.")
        
    if inputs['sleep_duration'] < 6.5:
        suggestions.append("Getting less than 6.5 hours of sleep can impact your health. Aim for a consistent sleep schedule to increase your sleep duration.")
        
    if inputs['bmi_category'] in ['Overweight', 'Obese']:
        suggestions.append("Your BMI category may be associated with sleep issues like sleep apnea. Improving diet and exercise can lead to better sleep.")

    if not suggestions and prediction > 6:
        suggestions.append("Your lifestyle habits seem well-balanced for good sleep. Keep up the great work!")
        
    return suggestions

# --- App UI ---
st.set_page_config(page_title="Sleep Health Predictor", page_icon="🩺")
st.title("🩺 Sleep Health Predictor")
st.markdown("Enter your health and lifestyle data to predict your sleep quality.")

st.header("Lifestyle and Biometric Inputs")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", min_value=1, max_value=120, value=30)
    sleep_duration = st.number_input("Sleep Duration (hours)", min_value=0.0, max_value=24.0, value=7.5, step=0.1)
    physical_activity_level = st.number_input("Physical Activity (minutes/day)", min_value=0, value=30)
    
with col2:
    bmi_category = st.selectbox("BMI Category", ["Underweight", "Normal", "Overweight", "Obese"])
    blood_pressure = st.text_input("Blood Pressure (e.g., 120/80)", value="120/80")
    daily_steps = st.number_input("Daily Steps", min_value=0, max_value=30000, value=8000)
    sleep_disorder = st.selectbox("Sleep Disorder", ["None", "Sleep Apnea", "Insomnia"])

stress_level = st.slider("Stress Level (1-10)", 1, 10, 5)


# --- Prediction button and Output ---
if st.button("Predict Sleep Quality"):
    try:
        # --- 1. Preprocess the input ---
        bp_systolic, bp_diastolic = map(float, blood_pressure.split('/'))
        
        user_inputs = {
            'gender': 0 if gender == 'Male' else 1,
            'age': age,
            'sleep_duration': sleep_duration,
            'physical_activity_level': physical_activity_level,
            'stress_level': stress_level,
            'bmi_category': ['Underweight', 'Normal', 'Overweight', 'Obese'].index(bmi_category),
            'daily_steps': daily_steps,
            'sleep_disorder': ['None', 'Sleep Apnea', 'Insomnia'].index(sleep_disorder),
            'bp_systolic': bp_systolic,
            'bp_diastolic': bp_diastolic
        }
        
        input_df = pd.DataFrame([user_inputs])
        
        # --- 2. Ensure column order is identical ---
        input_df = input_df[training_columns]

        # --- 3. Make and display prediction ---
        prediction_score = model.predict(input_df)[0]
        
        quality_label, delta_text = categorize_sleep_quality(prediction_score)

        st.metric(
            label="Predicted Sleep Quality",
            value=f"{quality_label}",
            delta=f"Score: {prediction_score}/10"
        )
        
        # --- 4. Display Suggestions Section ---
        st.markdown("---")
        st.subheader("💡 Personalized Suggestions")
        
        suggestion_inputs = user_inputs.copy()
        suggestion_inputs['bmi_category'] = bmi_category
        
        suggestions = generate_suggestions(suggestion_inputs, prediction_score)
        
        for suggestion in suggestions:
            st.markdown(f"- {suggestion}")

    except Exception as e:
        st.error(f"An error occurred: Please check your inputs. Details: {e}")