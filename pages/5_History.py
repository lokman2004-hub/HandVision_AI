import pandas as pd
import plotly.express as px
import streamlit as st

from src.history import clear, read
from src.ui import csv_bytes, page

page("Historique")
frame = read()
if frame.empty:
    st.info("Aucune prédiction enregistrée.")
    st.stop()
source_box, gesture_box, model_box, date_box = st.columns(4)
sources = source_box.multiselect("Source", sorted(frame.source.unique()))
gestures = gesture_box.multiselect("Geste", sorted(frame.gesture.unique()))
models = model_box.multiselect("Modèle", sorted(frame.model.unique()))
dates = pd.to_datetime(frame.timestamp, utc=True).dt.date
bounds = date_box.date_input("Période UTC", value=(dates.min(), dates.max()))
if isinstance(bounds, tuple) and len(bounds) == 2:
    frame = frame[dates.between(*bounds)]
if models:
    frame = frame[frame.model.isin(models)]
if sources:
    frame = frame[frame.source.isin(sources)]
if gestures:
    frame = frame[frame.gesture.isin(gestures)]
st.metric("Entrées filtrées", len(frame))
if not frame.empty:
    st.plotly_chart(px.histogram(frame, x="gesture", color="source",
                                 labels={"gesture": "Geste", "source": "Source"}))
st.dataframe(frame, hide_index=True)
st.download_button("Exporter la sélection", csv_bytes(frame), "handvision-historique.csv", "text/csv")
with st.expander("Supprimer l’historique"):
    confirmed = st.checkbox("Je confirme la suppression de toutes les entrées.")
    if st.button("Supprimer", disabled=not confirmed):
        clear()
        st.rerun()
