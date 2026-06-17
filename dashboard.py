import streamlit as st
from ultralytics import YOLO
import numpy as np
from PIL import Image

st.title("YOLO Hybrid App (Frontend UI)")
st.caption("Aplikasi Dashboard Deteksi Objek Custom")

# Ambil model dari cache
@st.cache_resource
def load_yolo():
    return YOLO("models/best.pt")

model = load_yolo()

uploaded_file = st.file_uploader("Unggah Gambar untuk Deteksi", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    frame = np.array(image)
    
    # Jalankan Prediksi
    results = model(frame, conf=0.25)
    annotated_frame = results[0].plot()
    
    st.image(annotated_frame, caption="Hasil Render Model Custom", use_container_width=True)