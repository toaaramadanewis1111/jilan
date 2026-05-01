import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
import os
import cv2

# ======================
# MODEL PATHS
# ======================
hiero_model_path = r"C:\Users\toaa ramadan\Desktop\comp vision project\final_project_cv-main\hieroglyphs_cnn.h5"
hiero_labels_path = r"C:\Users\toaa ramadan\Desktop\comp vision project\final_project_cv-main\hieroglyphs_labels.txt"

if not os.path.exists(hiero_model_path):
    raise FileNotFoundError("❌ Hieroglyph model not found!")

if not os.path.exists(hiero_labels_path):
    raise FileNotFoundError("❌ Labels file not found!")

# Load model
hiero_model = tf.keras.models.load_model(hiero_model_path)

# Load labels
with open(hiero_labels_path, "r", encoding="utf-8") as f:
    hiero_labels = [line.strip().split(":")[1] for line in f.readlines()]

# ======================
# STREAMLIT CONFIG
# ======================
st.set_page_config(
    page_title="Pharaonic Vision 🔺",
    page_icon="🏺",
    layout="centered"
)

# ======================
# DARK THEME
# ======================
st.markdown("""
<style>
.stApp {
    background-color: #000000;
    color: #ffffff;
}

h1, h2, h3 {
    color: #FFD700;
    text-align: center;
}

.stFileUploader {
    background-color: #111111;
    border-radius: 10px;
    padding: 10px;
}

.stButton>button {
    background-color: #FFD700;
    color: black;
    border-radius: 10px;
    font-weight: bold;
}
.stButton>button:hover {
    background-color: #ffcc00;
}
</style>
""", unsafe_allow_html=True)

# ======================
# TITLE
# ======================
st.title("🏺 Pharaonic Vision: Hieroglyph Classifier + Segmentation")

st.markdown("""
Upload an Egyptian hieroglyph and see:
- 🧠 AI Prediction  
- ✂️ Segmentation (visual edges)  
""")

# ======================
# UPLOAD
# ======================
uploaded_file = st.file_uploader("📜 Upload Image", type=["jpg", "jpeg", "png"])

# ======================
# PREPROCESS
# ======================
def preprocess(img):
    img = img.resize((64, 64))
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0)

# ======================
# FAKE SEGMENTATION
# ======================
def segmentation(img):
    img_np = np.array(img)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return edges

# ======================
# PREDICTION
# ======================
if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")

    st.image(img, caption="🖼 Original Image", use_column_width=True)

    # Prediction
    img_input = preprocess(img)
    preds = hiero_model.predict(img_input)
    idx = np.argmax(preds)

    label = hiero_labels[idx]

    # Segmentation
    seg = segmentation(img)

    # ======================
    # DISPLAY RESULTS
    # ======================
    col1, col2 = st.columns(2)

    with col1:
        st.image(img, caption="🖼 Original")

    with col2:
        st.image(seg, caption="✂️ Segmentation (Edges)", clamp=True)

    st.success(f"📜 **Predicted Hieroglyph:** {label}")

# ======================
# FOOTER
# ======================
st.markdown("""
<hr>
<center style="color:#888888;">
🌅 Made with Ancient Egyptian AI Spirit
</center>
""", unsafe_allow_html=True)