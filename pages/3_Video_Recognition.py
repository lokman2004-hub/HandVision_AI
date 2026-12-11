import av
import pandas as pd
import plotly.express as px
import streamlit as st

from src.history import record
from src.ui import page, predictor
from src.video import analyze_video

page("Reconnaissance sur vidéo")
engine = predictor()
upload = st.file_uploader("Vidéo à analyser", type=["mp4", "mov", "avi", "mkv", "webm"])
if upload:
    key = upload.file_id, engine.meta["name"], engine.meta["feature_digest"]
    if st.button("Analyser la vidéo", type="primary"):
        progress = st.progress(0.)
        try:
            data, counts, totals, latency = analyze_video(
                upload.getvalue(), upload.name, engine,
                lambda fraction, frames: progress.progress(fraction, text=f"{frames} images analysées"),
            )
            st.session_state.video_result = (key, data, counts, latency)
            for gesture, count in counts.items():
                score = totals[gesture] / count if gesture in totals else None
                record("vidéo", gesture, score, engine.meta["name"])
        except (OSError, ValueError, RuntimeError, av.error.FFmpegError) as exc:
            st.error(f"Analyse vidéo impossible. {exc}")
    saved = st.session_state.get("video_result")
    if saved and saved[0] == key:
        _, data, counts, latency = saved
        st.metric("Inférence moyenne par image", f"{latency:.1f} ms")
        st.video(data)
        st.download_button("Télécharger le MP4 annoté", data, "handvision.mp4", "video/mp4")
        chart = pd.DataFrame(counts.items(), columns=["Geste", "Images"])
        st.plotly_chart(px.bar(chart, x="Geste", y="Images"))
