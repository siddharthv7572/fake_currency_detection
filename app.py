# ==========================================
# FAKE CURRENCY DETECTOR - WEB APP (FINAL)
# ==========================================

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# CONFIG
IMG_SIZE = (224, 224)
MODEL_PATH = "model.h5"   # ✅ MATCHED

# PAGE SETTINGS
st.set_page_config(page_title="Fake Currency Detector", layout="centered")

# TITLE
st.markdown("<h1 style='text-align: center;'>💵 Fake Currency Detection</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Upload a currency image to check if it is REAL or FAKE</p>", unsafe_allow_html=True)

# LOAD MODEL
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# ERROR IF MODEL NOT FOUND
if model is None:
    st.error("❌ Model not found. Please run train.py first.")
    st.stop()

# PREPROCESS
def preprocess_image(img):
    img = img.resize(IMG_SIZE)
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# PREDICT
def predict(img):
    processed = preprocess_image(img)
    pred = model.predict(processed)[0][0]

    # ⚠️ Adjust based on class_indices output
    if pred > 0.5:
        return "✅ Real Currency", pred
    else:
        return "❌ Fake Currency", pred

# UPLOAD
uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("🔍 Detect"):
        with st.spinner("Analyzing..."):
            label, confidence = predict(image)

        if "Fake" in label:
            st.error(label)
        else:
            st.success(label)

        st.write(f"Confidence Score: {confidence:.4f}")