import streamlit as st
import cv2
import pandas as pd
import numpy as np
import joblib

# Load model
model = joblib.load("eeg_eye_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Eye State Detection", layout="centered")

st.title("👁️ Eye State Detection System")
st.markdown("""
### Modes Available:
- 📸 Webcam Eye Detection (Visual)
- 🧠 EEG-Based Eye State Prediction
""")

# Tabs
tab1, tab2 = st.tabs(["📸 Webcam Detection", "🧠 EEG CSV Prediction"])

# -----------------------------
# TAB 1: WEBCAM
# -----------------------------
with tab1:
    st.subheader("Webcam Eye Detection")

    eye_cascade = cv2.CascadeClassifier("haarcascade_eye.xml")
    run = st.checkbox("Start Webcam")

    frame_window = st.image([])
    cam = cv2.VideoCapture(0)

    while run:
        ret, frame = cam.read()
        if not ret:
            st.error("Webcam not accessible")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)

        if len(eyes) > 0:
            label = "Eyes Open"
            color = (0, 255, 0)
        else:
            label = "Eyes Closed"
            color = (0, 0, 255)

        for (x, y, w, h) in eyes:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        cv2.putText(frame, label, (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_window.image(frame)

    cam.release()

# -----------------------------
# TAB 2: EEG
# -----------------------------
with tab2:
    st.subheader("EEG Eye State Prediction")

    uploaded_file = st.file_uploader("Upload EEG CSV File", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("Uploaded Data Preview:", df.head())

        X = df.iloc[:, :-1] if df.shape[1] > 1 else df
        X_scaled = scaler.transform(X)

        preds = model.predict(X_scaled)

        df["Prediction"] = preds
        df["Eye State"] = df["Prediction"].map({1: "Eyes Open", 0: "Eyes Closed"})

        st.success("Prediction Completed")
        st.write(df.head())
