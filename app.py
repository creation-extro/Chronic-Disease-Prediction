import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os

# -------------------------------
# IBM-style reasoning function
# -------------------------------
def ibm_style_reasoning(risk, glucose, bmi, age, bp):
    """
    IBM watsonx-style reasoning and explainability layer
    """

    if risk < 30:
        risk_level = "Low"
        summary = "Most health indicators are within safe ranges."
    elif risk < 60:
        risk_level = "Moderate"
        summary = "Some health indicators require attention."
    else:
        risk_level = "High"
        summary = "Multiple health indicators suggest elevated risk."

    explanation = f"""
Risk Level: {risk_level}

Summary:
{summary}

Key Contributing Factors:
- Glucose Level: {glucose}
- Body Mass Index (BMI): {bmi}
- Age: {age}
- Blood Pressure: {bp}

Preventive Recommendations:
- Maintain a balanced and low-sugar diet
- Engage in regular physical activity
- Monitor glucose and blood pressure periodically
- Seek professional medical advice for further evaluation

⚠️ Disclaimer:
This system provides health risk awareness only and does not
constitute medical diagnosis or treatment advice.
"""
    return explanation


# -------------------------------
# Page config
# -------------------------------
st.set_page_config(
    page_title="Chronic Disease Prediction",
    layout="centered"
)

# -------------------------------
# Custom beige theme styling
# -------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F5F0E6;
    }

    h1, h2, h3 {
        color: #5A4632;
    }

    label {
        color: #6B4F3F !important;
        font-weight: 600;
    }

    input, textarea {
        background-color: #FFF8EE !important;
        border-radius: 10px;
    }

    .stButton>button {
        background-color: #D6C2A8;
        color: #3E2C1C;
        border-radius: 12px;
        padding: 0.5em 1.5em;
        font-weight: bold;
        border: none;
    }

    .stButton>button:hover {
        background-color: #C8B092;
        color: black;
    }

    .stAlert {
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------------
# Title & subtitle
# -------------------------------
st.markdown(
    "<h1 style='text-align:center;'>🩺 Chronic Disease Prediction System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; color:#6B4F3F;'>Aligned with SDG 3 – Good Health & Well-being</p>",
    unsafe_allow_html=True
)

# -------------------------------
# Banner Image (JPG – safe load)
# -------------------------------
image_path = r"C:\Users\Tejaswi\OneDrive\Desktop\Chronic_Disease_Prediction\assests\health_banner.jpg"
if os.path.exists(image_path):
    st.image(image_path, width=700)
else:
    st.info("Add `health_banner.jpg` inside the assets folder to display banner.")

# -------------------------------
# Load model
# -------------------------------
model, scaler = joblib.load("model/disease_model.pkl")

# -------------------------------
# Input section
# -------------------------------
st.subheader("Enter Patient Health Details")

preg = st.number_input("Pregnancies", 0, 20)
glucose = st.number_input("Glucose Level", 0, 200)
bp = st.number_input("Blood Pressure", 0, 150)
skin = st.number_input("Skin Thickness", 0, 100)
insulin = st.number_input("Insulin", 0, 900)
bmi = st.number_input("BMI", 0.0, 70.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0)
age = st.number_input("Age", 1, 120)

# -------------------------------
# Prediction logic
# -------------------------------
if st.button("Predict Disease Risk"):
    input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])

    try:
        scaled_data = scaler.transform(input_data)
        probability = model.predict_proba(scaled_data)[0][1]
    except:
        probability = model.predict_proba(input_data)[0][1]

    risk_percent = probability * 100

    reasoning_text = ibm_style_reasoning(
        risk_percent,
        glucose,
        bmi,
        age,
        bp
    )

    # ---------------------------
    # Results
    # ---------------------------
    st.subheader("Prediction Result")

    if risk_percent < 30:
        st.success(f"Low Risk ({risk_percent:.2f}%)")
    elif risk_percent < 60:
        st.warning(f"Moderate Risk ({risk_percent:.2f}%)")
    else:
        st.error(f"High Risk ({risk_percent:.2f}%)")

    st.subheader("🧠 AI Explanation & Preventive Guidance")
    st.text(reasoning_text)

# -------------------------------
# Feature importance (optional)
# -------------------------------
st.subheader("Key Risk Factors")

try:
    fi = pd.read_csv("model/feature_importance.csv")
    st.dataframe(fi)
except:
    st.info("Feature importance available for tree-based models only.")
