"""Décodage, annotation et export des vidéos."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2

from .preprocessing import limit_frame


def analyze_video(content, filename, engine, on_progress):
    counts, totals, timings = Counter(), Counter(), []
    with TemporaryDirectory(prefix="handvision-") as directory:
        source = Path(directory) / f"input{Path(filename).suffix.lower()}"
        source.write_bytes(content)
        result = Path(directory) / "annotated.mp4"
        with av.open(str(source)) as incoming, av.open(str(result), "w") as outgoing:
            if not incoming.streams.video:
                raise ValueError("Aucune piste vidéo.")
            video = incoming.streams.video[0]
            rate = video.average_rate or 25
            stream = None
            for i, frame in enumerate(incoming.decode(video), 1):
                image = limit_frame(frame.to_ndarray(format="bgr24"))
                prediction = engine.predict(image)
                counts[prediction.label] += 1
                timings.append(prediction.milliseconds)
                if prediction.confidence is not None:
                    totals[prediction.label] += prediction.confidence
                annotated = prediction.image
                caption = prediction.label.encode("ascii", "replace").decode()
                cv2.putText(annotated, caption, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                            .65, (60, 255, 220), 2, cv2.LINE_AA)
                if stream is None:
                    stream = outgoing.add_stream("libx264", rate=rate)
                    h, w = annotated.shape[:2]
                    stream.width, stream.height = max(2, w - w % 2), max(2, h - h % 2)
                    stream.pix_fmt = "yuv420p"
                if annotated.shape[:2] != (stream.height, stream.width):
                    annotated = cv2.resize(annotated, (stream.width, stream.height))
                for packet in stream.encode(av.VideoFrame.from_ndarray(annotated, format="bgr24")):
                    outgoing.mux(packet)
                if i % 10 == 0:
                    on_progress(min(i / video.frames, .99) if video.frames else 0., i)
            if stream is None:
                raise ValueError("Aucune image vidéo décodable.")
            for packet in stream.encode():
                outgoing.mux(packet)
        on_progress(1., sum(counts.values()))
        return result.read_bytes(), counts, totals, sum(timings) / len(timings)

