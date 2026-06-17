import streamlit as st
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from starlette.routing import Mount
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import io

# 1. Definisikan FastAPI untuk Backend API
api = FastAPI(title="YOLO API Sub-System")

# Load model di level backend global
model = YOLO("models/best.pt")

@api.post("/predict")
async def api_predict(file: UploadFile = File(...)):
    try:
        file_bytes = await file.read()
        image = Image.open(io.BytesIO(file_bytes))
        frame = np.array(image)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        results = model(frame, conf=0.25)
        
        detections = []
        for r in results:
            for box in r.boxes:
                detections.append({
                    "class_name": model.names[int(box.cls[0])],
                    "confidence": round(float(box.conf[0]), 2),
                    "bbox": [round(c, 2) for c in box.xyxy[0].tolist()]
                })
                
        return {"status": "success", "data": detections}
    except Exception as e:
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)


# 2. Bungkus ke dalam st.App (Gunakan file dashboard.py sebagai UI)
print("\n" + "="*50)
print("Starlette Engine & FastAPI Active!")
print("Frontend Dashboard -> http://localhost:8501")
print("API Swagger Docs   -> http://localhost:8501/api/docs")
print("="*50 + "\n")

# Route /api akan otomatis dialihkan menuju FastAPI
app = st.App(
    script_path="dashboard.py", 
    routes=[
        Mount("/api", app=api)
    ]
)