import uuid

import streamlit as st

from src.collection import CONDITIONS, UNKNOWN, capture, evaluate_rgb, read_captures
from src.config import CLASSES, LANDMARKER
from src.preprocessing import decode_image
from src.ui import available, csv_bytes, detector, page, predictor

page("Collecte et évaluation webcam")
st.caption("L’enregistrement volontaire conserve les landmarks, les conditions et le résultat éventuel. "
           "Les images de la webcam ne sont pas enregistrées sur disque.")
if not LANDMARKER.is_file():
    st.error("Le fichier hand_landmarker.task est nécessaire pour la collecte.")
    st.stop()
engine = predictor() if any(available(name) for name in ("best_model", "svm", "random_forest")) else None
if engine is None:
    st.info("Vous pouvez collecter des points dès maintenant. L’évaluation supervisée nécessite un classifieur.")
if "capture_session" not in st.session_state:
    st.session_state.capture_session = uuid.uuid4().hex[:10]
if st.button("Démarrer une nouvelle série"):
    st.session_state.capture_session = uuid.uuid4().hex[:10]
expected = st.selectbox("Geste réalisé", (*CLASSES, UNKNOWN))
choices = {
    "lighting": ("Éclairage", ["Uniforme", "Faible", "Contre-jour"]),
    "background": ("Arrière-plan", ["Uni", "Chargé"]),
    "distance": ("Distance", ["Proche", "Moyenne", "Éloignée"]),
    "side": ("Main", ["Droite", "Gauche"]),
    "orientation": ("Orientation", ["Frontale", "Inclinée", "Profil"]),
}
columns = st.columns(3)
conditions = [columns[i % 3].selectbox(*choices[field]) for i, field in enumerate(CONDITIONS)]
photo = st.camera_input("Capturer une image")
if photo and st.button("Enregistrer cet exemple", type="primary"):
    try:
        image = decode_image(photo.getvalue())
        capture(image, expected, st.session_state.capture_session, conditions,
                detector(.5, LANDMARKER.stat().st_mtime_ns), engine)
        st.success("Tentative enregistrée dans la série actuelle.")
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(f"Capture impossible. {exc}")
frame = read_captures()
st.metric("Tentatives locales", len(frame))
st.dataframe(frame.groupby("label").detected.agg(tentatives="size", landmarks="sum")
             .reindex((*CLASSES, UNKNOWN), fill_value=0))
st.download_button("Exporter les caractéristiques et les résultats", csv_bytes(frame),
                   "handvision-webcam.csv", "text/csv")
summary, conditions_table = evaluate_rgb(frame)
if not summary.empty:
    st.subheader("Évaluation RGB")
    st.dataframe(summary)
    st.dataframe(conditions_table, hide_index=True)
