import plotly.express as px
import streamlit as st

from src.history import record
from src.preprocessing import decode_image
from src.ui import bgr_bytes, page, predictor

page("Reconnaissance sur image")
engine = predictor()
upload = st.file_uploader("Image à analyser", type=["png", "jpg", "jpeg"])
if upload:
    data = upload.getvalue()
    try:
        image = decode_image(data)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    revision = engine.meta["name"], engine.meta["feature_digest"]
    if st.button("Analyser", type="primary"):
        try:
            prediction = engine.predict(image)
            st.session_state.image_result = (data, revision, prediction)
            record("image", prediction.label, prediction.confidence, engine.meta["name"])
        except (ValueError, RuntimeError) as exc:
            st.error(f"Analyse impossible. {exc}")
    saved = st.session_state.get("image_result")
    if saved and saved[:2] == (data, revision):
        prediction = saved[2]
        left, right = st.columns(2)
        left.image(image, channels="BGR", caption="Original")
        right.image(prediction.image, channels="BGR", caption="Landmarks")
        label, confidence, timing = st.columns(3)
        label.metric("Geste", prediction.label)
        confidence.metric("Confiance", "—" if prediction.confidence is None else f"{prediction.confidence:.1%}")
        timing.metric("Inférence", f"{prediction.milliseconds:.1f} ms")
        if prediction.hands > 1:
            st.caption("La main valide occupant la plus grande surface est classée.")
        if prediction.probabilities:
            st.plotly_chart(px.bar(x=list(prediction.probabilities), y=list(prediction.probabilities.values()),
                                   labels={"x": "Classe", "y": "Probabilité"}))
        st.download_button("Télécharger l’image annotée", bgr_bytes(prediction.image),
                           "handvision.png", "image/png")
