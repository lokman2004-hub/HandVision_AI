import json

import streamlit as st

from src.config import CLASSES, LANDMARKER, MODELS, MODEL_NAMES
from src.ui import available, page

def home():
    page("HandVision AI")
    st.markdown("Reconnaissance de gestes de la main sur image, vidéo et webcam. "
                "Le pipeline fonctionne sur CPU et utilise OpenCV, MediaPipe Tasks et scikit-learn.")
    status, svm, forest = st.columns(3)
    status.metric("MediaPipe", "Disponible" if LANDMARKER.is_file() else "Absent")
    svm.metric("SVM", "Disponible" if available("svm") else "Absent")
    forest.metric("Random Forest", "Disponible" if available("random_forest") else "Absent")

    metadata = MODELS / "model_metadata.json"
    if metadata.is_file() and available("best_model"):
        report = json.loads(metadata.read_text())
        st.subheader(f"Modèle sélectionné · {MODEL_NAMES[report['name']]}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Accuracy système sur test", f"{report['test']['system_accuracy']:.1%}")
        c2.metric("F1 macro système sur test", f"{report['test']['system_f1_macro']:.1%}")
        c3.metric("Détection MediaPipe sur test", f"{report['test']['detection_rate']:.1%}")
    else:
        st.info("Les résultats de classification apparaîtront après l’évaluation des modèles.")

    st.subheader("Pipeline")
    st.markdown("Source → Prétraitement OpenCV → 21 points 3D MediaPipe → "
                "Caractéristiques → SVM ou Random Forest → Score et rejet")

    st.subheader("Gestes Leap Motion")
    descriptions = ("Paume", "L", "Poing", "Poing déplacé", "Pouce", "Index",
                    "OK", "Paume déplacée", "C", "Vers le bas")
    st.table({"Classe": CLASSES, "Geste": descriptions})


st.navigation({
    "HandVision AI": [st.Page(home, title="Accueil", default=True)],
    "Reconnaissance": [
        st.Page("pages/1_Live_Recognition.py", title="Direct"),
        st.Page("pages/2_Image_Recognition.py", title="Image"),
        st.Page("pages/3_Video_Recognition.py", title="Vidéo"),
    ],
    "Expériences": [
        st.Page("pages/4_Model_Performance.py", title="Performances"),
        st.Page("pages/5_History.py", title="Historique"),
        st.Page("pages/6_Data_Collection.py", title="Collecte webcam"),
    ],
}).run()
