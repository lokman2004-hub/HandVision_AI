import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import CLASSES, METRICS, MODEL_NAMES
from src.ui import page, report_csv

page("Performances des modèles")
coverage = report_csv(METRICS / "feature_extraction_results.csv")
if coverage is not None:
    st.subheader("Couverture MediaPipe")
    global_rate = coverage[coverage.group.eq("global")].iloc[0]
    st.metric("Détection globale", f"{global_rate.rate:.1%}", f"{int(global_rate.detected):,} images utilisables")
    grouping = st.selectbox("Ventilation", ["label", "subject_id", "split"],
                            format_func={"label": "Classe", "subject_id": "Participant", "split": "Ensemble"}.get)
    st.plotly_chart(px.bar(coverage[coverage.group.eq(grouping)], x="value", y="rate",
                           hover_data=["detected", "total"], labels={"value": "Groupe", "rate": "Taux"}))
comparison = report_csv(METRICS / "model_comparison.csv")
if comparison is None:
    st.info("Aucune évaluation de classification disponible. Consultez le notebook 03 pour le diagnostic.")
    st.stop()
best = comparison.loc[comparison.selected].iloc[0]
st.subheader(f"Modèle sélectionné · {MODEL_NAMES[best.model]}")
measures = {"accuracy": "Accuracy", "precision_macro": "Précision macro",
            "recall_macro": "Rappel macro", "f1_macro": "F1 macro", "f1_weighted": "F1 pondéré"}
for box, (key, name) in zip(st.columns(len(measures)), measures.items()):
    box.metric(name, f"{best['system_' + key]:.1%}")
scope = st.radio("Population évaluée", ["system", "detected", "validation_system", "validation"], horizontal=True,
                 format_func={"system": "Test complet", "detected": "Test détecté", "validation_system": "Validation complète", "validation": "Validation détectée"}.get)
columns = [f"{scope}_{metric}" for metric in measures]
scores = comparison.set_index("model")[columns].rename(index=MODEL_NAMES,
                columns={f"{scope}_{k}": v for k, v in measures.items()})
st.plotly_chart(px.bar(scores.reset_index().melt(id_vars="model"),
                       x="variable", y="value", color="model", barmode="group",
                       labels={"variable": "Métrique", "value": "Score", "model": "Modèle"}))
st.dataframe(comparison[["model", "test_inference_ms", "detection_rate", "detection_failures",
                         "training_seconds", "bytes"]], hide_index=True)
name = st.selectbox("Modèle détaillé", list(MODEL_NAMES), format_func=MODEL_NAMES.get)
stem = f"{name}_{scope if scope.startswith('validation') else 'test_' + scope}"
matrix = report_csv(METRICS / f"{stem}_confusion.csv", index_col=0)
if matrix is not None:
    st.plotly_chart(px.imshow(matrix, text_auto=True, aspect="auto",
                              labels={"x": "Prédit", "y": "Vrai", "color": "Images"}))
classification = METRICS / f"{stem}_classification.json"
if classification.is_file():
    report = pd.DataFrame.from_dict(json.loads(classification.read_text()), orient="index").loc[list(CLASSES)]
    st.dataframe(report)
importance = report_csv(METRICS / "random_forest_importance.csv")
if importance is not None:
    st.subheader("Importance des coordonnées · Random Forest")
    st.plotly_chart(px.bar(importance.head(20).iloc[::-1], x="importance", y="feature",
                           orientation="h"))
