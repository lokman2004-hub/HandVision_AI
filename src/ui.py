import hashlib

import cv2
import pandas as pd
import streamlit as st

from .config import LANDMARKER, MODEL_NAMES
from .hand_detector import HandDetector
from .predictor import Predictor, load_model, model_paths


def page(title):
    st.set_page_config(page_title=f"{title} · HandVision AI", page_icon="✋", layout="wide")
    st.title(title)


def available(name):
    return all(path.is_file() for path in model_paths(name))


@st.cache_resource
def cached_model(name, signature):
    return load_model(name)


@st.cache_resource
def detector(confidence, signature):
    return HandDetector(confidence=confidence)


@st.cache_data
def asset_digest(signature):
    return hashlib.sha256(LANDMARKER.read_bytes()).hexdigest()


def predictor():
    options = {"best_model": "Modèle sélectionné", **MODEL_NAMES}
    available_models = [key for key in options if available(key)]
    if not available_models:
        st.warning("Modèles de classification indisponibles. Exécutez les notebooks 03 à 06.")
        st.stop()
    name = st.sidebar.selectbox("Modèle", available_models, format_func=options.get)
    try:
        params = tuple(path.stat().st_mtime_ns for path in model_paths(name))
        model, meta = cached_model(name, params)
        signature = LANDMARKER.stat().st_mtime_ns
        settings = meta["preprocessing"]
        if settings["landmarker_sha256"] != asset_digest(signature):
            raise ValueError("Le fichier MediaPipe diffère de celui utilisé à l’entraînement.")
        rescue = settings.get("fallback")
        fallback = detector(rescue["confidence"], signature) if rescue else None
        return Predictor(detector(settings["confidence"], signature), model, meta, fallback)
    except Exception as exc:
        st.error(f"Impossible de charger le moteur. {exc}")
        st.stop()


def bgr_bytes(image):
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Impossible d’encoder l’image annotée.")
    return encoded.tobytes()


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8-sig")


def report_csv(path, **kwargs):
    return pd.read_csv(path, **kwargs) if path.is_file() else None

