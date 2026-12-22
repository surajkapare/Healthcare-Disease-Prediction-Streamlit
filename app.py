import streamlit as st
import pandas as pd
import joblib
import json

st.set_page_config(
    page_title="Healthcare Disease Prediction",
    page_icon="🩺",
    layout="centered"
)

@st.cache_resource
def load_artifacts():
    model = joblib.load("ML_MODEL_D.pkl")
    with open("scaler_params.json", "r", encoding="utf-8") as f:
        scaler_params = json.load(f)
    return model, scaler_params

model, scaler_params = load_artifacts()

st.title("🩺 Healthcare Disease Analysis & Prediction")
st.write(
    "Enter the patient information below to get a prediction from the "
    "trained machine-learning model."
)

with st.form("patient_form"):
    st.subheader("Patient Information")

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=30, step=1)
        sex = st.selectbox("Sex", ["Female", "Male"])
        bmi = st.number_input("BMI", min_value=5.0, max_value=100.0, value=24.0, step=0.1)
        blood_pressure = st.number_input(
            "Blood Pressure", min_value=40.0, max_value=250.0, value=120.0, step=1.0
        )
        glucose_level = st.number_input(
            "Glucose Level", min_value=20.0, max_value=500.0, value=100.0, step=1.0
        )

    with col2:
        cholesterol = st.number_input(
            "Cholesterol", min_value=50.0, max_value=600.0, value=180.0, step=1.0
        )
        heart_rate = st.number_input(
            "Heart Rate", min_value=20.0, max_value=250.0, value=75.0, step=1.0
        )
        smoking = st.selectbox("Smoking", ["No", "Yes"])
        family_history = st.selectbox("Family History", ["No", "Yes"])
        physical_activity = st.selectbox(
            "Physical Activity", ["High", "Low", "Moderate"]
        )
        sleep_hours = st.number_input(
            "Sleep Hours", min_value=0.0, max_value=24.0, value=7.0, step=0.1
        )

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    # These mappings and this column order must match the training notebook.
    encoded = {
        "sex": {"Female": 0, "Male": 1}[sex],
        "smoking": {"No": 0, "Yes": 1}[smoking],
        "family_history": {"No": 0, "Yes": 1}[family_history],
        "physical_activity": {"High": 0, "Low": 1, "Moderate": 2}[physical_activity],
    }

    input_data = pd.DataFrame([{
        "age": age,
        "sex": encoded["sex"],
        "bmi": bmi,
        "blood_pressure": blood_pressure,
        "glucose_level": glucose_level,
        "cholesterol": cholesterol,
        "heart_rate": heart_rate,
        "smoking": encoded["smoking"],
        "family_history": encoded["family_history"],
        "physical_activity": encoded["physical_activity"],
        "sleep_hours": sleep_hours
    }])

    # Apply the exact training-set StandardScaler parameters.
    input_data = input_data[scaler_params["feature_order"]]
    input_scaled = (
        input_data.to_numpy() - scaler_params["mean"]
    ) / scaler_params["scale"]
    prediction = model.predict(input_scaled)[0]

    st.subheader("Prediction Result")
    if prediction == "Yes":
        st.warning("The model predicts: Yes")
    else:
        st.success("The model predicts: No")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_scaled)[0]
        class_probabilities = dict(zip(model.classes_, probabilities))
        st.metric(
            "Model probability for predicted class",
            f"{class_probabilities[prediction] * 100:.2f}%"
        )
        st.caption(
            "This is the model's estimated class probability, not a clinical "
            "risk score or a confirmed diagnosis."
        )

st.divider()
st.caption(
    "Educational project only. This model is not a medical diagnostic tool. "
    "Do not use its output to make healthcare decisions. Consult a qualified "
    "healthcare professional for medical assessment."
)
