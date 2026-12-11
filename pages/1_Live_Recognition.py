from time import perf_counter

import av
import cv2
import streamlit as st
from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer

from src.history import record
from src.temporal_smoothing import TemporalSmoothing
from src.preprocessing import limit_frame
from src.ui import page, predictor

page("Reconnaissance en direct")
st.caption("Cliquez sur START et autorisez la caméra. Une connexion HTTPS ou localhost est requise. "
           "Les performances en RGB dépendent des conditions de capture.")
engine = predictor()
smooth = st.checkbox("Stabiliser les gestes", value=True)


class LiveProcessor:
    def __init__(self):
        self.smoother = TemporalSmoothing()
        self.latest = None
        self.logged = None
        self.last_log = 0

    def recv(self, frame):
        now = perf_counter()
        fps = 1 / (now - self.latest) if self.latest and now > self.latest else 0
        self.latest = now
        image = limit_frame(frame.to_ndarray(format="bgr24"), 640)
        try:
            prediction = engine.predict(image)
            label = self.smoother.update(prediction.label) if smooth else prediction.label
            confidence = prediction.probabilities.get(label, prediction.confidence)
            scores = "" if confidence is None else f" {confidence:.0%}"
            caption = f"{label}{scores} | {fps:.1f} FPS | {prediction.milliseconds:.0f} ms"
            if label != self.logged and now - self.last_log >= 1:
                record("webcam", label, confidence, engine.meta["name"])
                self.last_log, self.logged = now, label
            image = prediction.image
        except (ValueError, RuntimeError):
            caption = "Frame non analysee"
        cv2.putText(image, caption, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (60, 255, 220), 2, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(image, format="bgr24")


webrtc_streamer(key=f"handvision-{engine.meta['name']}-{smooth}", mode=WebRtcMode.SENDRECV,
                rtc_configuration=RTCConfiguration({"iceServers": []}),
                media_stream_constraints={"video": {"width": {"ideal": 640}}, "audio": False},
                video_processor_factory=LiveProcessor)
