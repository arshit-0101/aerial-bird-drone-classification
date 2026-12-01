"""Streamlit app: Bird / Drone classification and optional YOLOv8 detection."""
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps

from src.common import DEVICE, build_model, eval_tf

CLF = Path("models/best_model.pth")
DET = Path("models/yolo_best.pt")


@st.cache_resource
def load_classifier():
    ck = torch.load(CLF, map_location=DEVICE, weights_only=True)
    model = build_model(ck["name"], len(ck["classes"]), weights=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(DEVICE).eval(), ck["classes"], ck["name"]


@st.cache_resource
def load_detector():
    from ultralytics import YOLO
    return YOLO(DET)


st.set_page_config(page_title="Aerial Object Classifier", page_icon="🛰️")
st.title("Aerial Object Classification & Detection")
st.caption("Upload an aerial image to check whether it shows a bird or a drone.")

file = st.file_uploader("Image", type=["jpg", "jpeg", "png"])
use_det = st.checkbox("Also run YOLOv8 detection", disabled=not DET.exists())
conf = st.slider("Detection confidence threshold", 0.05, 0.95, 0.25) if use_det else 0.25

if file:
    try:
        image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except Exception:
        st.error("Could not read this image.")
        st.stop()
    st.image(image)

    if CLF.exists():
        model, classes, name = load_classifier()
        with torch.no_grad():
            probs = model(eval_tf(image).unsqueeze(0).to(DEVICE)).softmax(1)[0].cpu()
        i = int(probs.argmax())
        st.subheader(f"Prediction: {classes[i].title()}")
        st.metric("Confidence", f"{probs[i].item():.1%}")
        for c, p in zip(classes, probs.tolist()):
            st.progress(p, text=f"{c.title()}: {p:.1%}")
        st.caption(f"Model: {name}. It only knows these classes, so any other "
                   "object is still labelled as one of them.")
    else:
        st.error("No classifier found. Train and evaluate first (see README).")

    if use_det:
        result = load_detector().predict(image, conf=conf, verbose=False)[0]
        st.subheader(f"Detections: {len(result.boxes)}")
        st.image(result.plot()[:, :, ::-1])  # BGR to RGB
