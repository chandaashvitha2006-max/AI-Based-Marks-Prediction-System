import os
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI Marks Prediction System", page_icon="🎓", layout="centered")

MODEL_PATH = "marks_model.pkl"


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        subprocess.run([sys.executable, "train_model.py"], check=True)
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("AI-Based Marks Prediction System")
st.write("Enter the student's study details below to predict their final marks.")

col1, col2 = st.columns(2)

with col1:
    study_hours = st.number_input("Daily Study Hours", min_value=0.0, max_value=16.0, value=4.5, step=0.1)
    attendance = st.number_input("Attendance (%)", min_value=0.0, max_value=100.0, value=85.0, step=0.5)
    sleep_hours = st.number_input("Sleep Hours / Day", min_value=0.0, max_value=14.0, value=7.0, step=0.1)

with col2:
    previous_marks = st.number_input("Previous Exam Marks", min_value=0.0, max_value=100.0, value=78.0, step=0.5)
    assignments_done = st.number_input("Assignments Completed (%)", min_value=0.0, max_value=100.0, value=90.0, step=0.5)

if st.button("Predict Marks", type="primary", use_container_width=True):
    features = np.array([[study_hours, attendance, previous_marks, sleep_hours, assignments_done]])
    pred = float(model.predict(features)[0])
    pred = round(max(0.0, min(100.0, pred)), 2)

    st.success(f"Predicted Marks: {pred} / 100")

    chart_df = pd.DataFrame(
        {
            "Metric": ["Attendance", "Previous Marks", "Assignments %", "Predicted Marks"],
            "Score": [attendance, previous_marks, assignments_done, pred],
        }
    ).set_index("Metric")
    st.bar_chart(chart_df)

with st.expander("Retrain Model with Custom CSV"):
    st.caption("Place student_marks.csv in the project folder and click below.")
    if st.button("Retrain Model"):
        subprocess.run([sys.executable, "train_model.py"], check=True)
        st.cache_resource.clear()
        st.rerun()
