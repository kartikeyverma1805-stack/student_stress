from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
STUDENT_TYPES = {"School": 0, "College": 1, "Working student": 2}

st.set_page_config(page_title="Student Stress Predictor", page_icon="🎓")


@st.cache_resource
def load_artifacts():
    return joblib.load(BASE / "student_stress_model.pkl"), joblib.load(BASE / "scaler.pkl")


model, scaler = load_artifacts()

st.title("🎓 Student Stress Predictor")
st.write("Enter your daily habits to estimate your stress level.")

with st.form("inputs"):
    left, right = st.columns(2)
    with left:
        student_type = st.selectbox("Student type", list(STUDENT_TYPES))
        sleep = st.slider("Sleep hours per day", 0.0, 12.0, 6.5, 0.5)
        study = st.slider("Study hours per day", 0.0, 16.0, 4.5, 0.5)
        social = st.slider("Social media hours per day", 0.0, 12.0, 3.5, 0.5)
    with right:
        attendance = st.slider("Attendance (%)", 0, 100, 80)
        pressure = st.slider("Exam pressure (0–10)", 0, 10, 5)
        support = st.slider("Family support (0–10)", 0, 10, 6)
    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    row = pd.DataFrame(
        [[STUDENT_TYPES[student_type], sleep, study, social, attendance, pressure, support]],
        columns=model.feature_names_in_,
    )
    scaled = pd.DataFrame(scaler.transform(row), columns=row.columns)
    probability = model.predict_proba(scaled)[0, 1]

    if model.predict(scaled)[0] == 1:
        st.error("**High stress**")
    else:
        st.success("**Low stress**")
    st.metric("Estimated probability of high stress", f"{probability:.0%}")
    st.progress(float(probability))

st.caption("A student project for learning purposes, not a medical or psychological assessment.")
