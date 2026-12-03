import streamlit as st, joblib, cv2, numpy as np
from skimage.feature import hog

data = joblib.load("best_model.pkl")
model, classes, use_hog = data["model"], data["classes"], data["use_hog"]

st.title("Car / Cricket Ball / Ice-Cream Cone Classifier")
file = st.file_uploader("Image upload karein", type=["jpg", "jpeg", "png"])

if file:
    arr = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width=300)

    gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (128, 128))
    if use_hog:
        feat = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                    cells_per_block=(2, 2), block_norm="L2-Hys")
    else:
        feat = gray.flatten() / 255.0

    pred = model.predict([feat])[0]
    st.success(f"Prediction: {classes[pred]}")