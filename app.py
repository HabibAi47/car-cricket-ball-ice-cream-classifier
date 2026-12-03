from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
from skimage.feature import hog


# These thresholds reject uncertain predictions. Adjust them after checking
# confidence scores for correct and unrelated images from your dataset.
MIN_CONFIDENCE = 0.75
MIN_CONFIDENCE_MARGIN = 0.20

MODEL_PATH = Path(__file__).resolve().with_name("best_model.pkl")

st.title("Car / Cricket Ball / Ice-Cream Cone Classifier")
st.caption(
    "Upload a clear image containing a car, cricket ball, or ice-cream cone. "
    "Other images may be rejected."
)

if not MODEL_PATH.is_file():
    st.error("Model file not found. Put best_model.pkl beside app.py in your repository.")
    st.stop()

try:
    data = joblib.load(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load best_model.pkl: {exc}")
    st.stop()

model = data["model"]
classes = data["classes"]
use_hog = data["use_hog"]

uploaded_file = st.file_uploader(
    "Upload an image", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

    if image is None:
        st.error("Invalid picture. Please upload a readable JPG, JPEG, or PNG image.")
        st.stop()

    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=300)

    gray = cv2.resize(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
        (128, 128),
    )
    if use_hog:
        features = hog(
            gray,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
        )
    else:
        features = gray.flatten() / 255.0

    if not hasattr(model, "predict_proba"):
        st.error(
            "This saved model cannot estimate confidence. "
            "Please use the Logistic Regression model saved by the project notebook."
        )
        st.stop()

    probabilities = np.asarray(model.predict_proba([features])[0], dtype=float)
    order = np.argsort(probabilities)
    best_column = int(order[-1])
    confidence = float(probabilities[best_column])
    runner_up = float(probabilities[order[-2]]) if len(order) > 1 else 0.0
    margin = confidence - runner_up

    if confidence < MIN_CONFIDENCE or margin < MIN_CONFIDENCE_MARGIN:
        st.error(
            "Invalid picture or unclear result. Please upload a clear image "
            "of a car, cricket ball, or ice-cream cone."
        )
    else:
        predicted_class = model.classes_[best_column]
        st.success(f"Prediction: {classes[int(predicted_class)]}")
        st.caption(f"Model confidence: {confidence:.0%}")
