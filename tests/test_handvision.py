from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src.config import CLASSES, COORDS, ROOT
from src.feature_extractor import add_spatial, raw_vector
from src.hand_detector import Hand, HandDetector
from src.normalization import normalize
from src.predictor import Predictor, load_model
from src.preprocessing import decode_image, foreground_crop, preprocess
from src.temporal_smoothing import TemporalSmoothing
from src.training import check_splits, tune_threshold


def points():
    return np.random.default_rng(42).uniform(.2, .6, size=(21, 3))


@pytest.mark.parametrize("method", ["standard", "clahe", "histogram"])
def test_preprocessing(method):
    image = np.zeros((16, 32, 3), dtype=np.uint8)
    image[4, 5] = [10, 22, 80]
    pixels = preprocess(image, method)
    assert pixels.shape == image.shape and pixels.dtype == np.uint8
    if method == "standard":
        assert list(pixels[4, 5]) == [80, 22, 10]


def test_crop_returns_origin_and_original_coordinates():
    image = np.zeros((60, 120, 3), np.uint8)
    image[24:49, 76:96] = 255
    region, (x, y) = foreground_crop(image)
    assert region.shape[1] < image.shape[1]
    assert (region[24-y:49-y, 76-x:96-x] == 255).all()


def test_vectors_and_geometry():
    original = points()
    raw = raw_vector(original)
    assert raw.shape == (63,)
    normalized = normalize(original, "Right", .5)
    left = original.copy()
    left[:, 0] = 1 - left[:, 0]
    np.testing.assert_allclose(normalized, normalize(3 * left + .25, "Left", .5))
    np.testing.assert_allclose(normalized[:3], 0)
    combined = add_spatial(normalized, raw, .5)
    assert combined.shape == (1, 66)
    np.testing.assert_allclose(combined[0, -3:-1], original[0, :2])


def test_invalid_input():
    for content in (b"", b"not an image"):
        with pytest.raises(ValueError):
            decode_image(content)
    with pytest.raises(ValueError):
        preprocess(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        preprocess(np.zeros((3, 3, 3), np.uint8), "unknown")
    with pytest.raises(ValueError):
        raw_vector(np.full((21, 3), np.nan))
    with pytest.raises(ValueError):
        raw_vector(np.zeros((20, 3)))
    with pytest.raises(ValueError):
        normalize(np.zeros((21, 3)), "Left")


def test_model_and_prediction(tmp_path, monkeypatch):
    import json
    import src.predictor as source

    monkeypatch.setattr(source, "MODELS", tmp_path)
    with pytest.raises(FileNotFoundError):
        load_model("svm")
    model = DummyClassifier(strategy="prior").fit(np.zeros((4, 63)),
                                                  [CLASSES[0]] * 3 + [CLASSES[1]])
    joblib.dump(model, tmp_path / "svm.joblib")
    meta = dict(name="svm", classes=model.classes_.tolist(), feature_order=list(COORDS),
                representation="raw", threshold=.8,
                preprocessing={"method": "standard", "crop": False, "rotations": []})
    (tmp_path / "svm_metadata.json").write_text(json.dumps(meta))
    model, meta = load_model("svm")

    class FakeDetector:
        def __init__(self, hands):
            self.hands = hands

        def detect(self, *args):
            return self.hands

    image = np.zeros((24, 36, 3), np.uint8)
    result = Predictor(FakeDetector([]), model, meta).predict(image)
    assert result.label == "Aucune main"
    assert result.confidence is None and not result.probabilities
    detector = FakeDetector([Hand(points(), "Right"), Hand(points() * .5, "Left")])
    result = Predictor(detector, model, meta).predict(image)
    assert result.label == "Geste incertain" and result.confidence == .75 and result.hands == 2
    assert result.image.any() and not image.any()
    meta["threshold"] = .7
    assert Predictor(detector, model, meta).predict(image).label == CLASSES[0]


def test_actual_detector_handles_blank_image():
    asset = ROOT / "models/hand_landmarker.task"
    if not asset.is_file():
        pytest.skip("Modèle MediaPipe non installé.")
    with HandDetector(path=asset) as detector:
        assert detector.detect(np.zeros((120, 160, 3), np.uint8)) == []


def test_temporal_smoothing():
    window = TemporalSmoothing(3)
    assert [window.update(x) for x in ["A", "A", "B", "B"]] == ["A", "A", "A", "B"]
    assert window.update("Aucune main") == "Aucune main"
    assert window.update("C") == "C"


def test_leakage_checks():
    frames = pd.DataFrame({"subject_id": ["00", "06", "07", "08"],
                           "split": ["train", "train", "validation", "test"],
                           "digest": ["a", "a", "b", "c"]})
    assert check_splits(frames) == set()
    frames.loc[3, "digest"] = "a"
    assert check_splits(frames) == {"a"}
    frames.loc[2, "subject_id"] = "06"
    with pytest.raises(ValueError):
        check_splits(frames)


def test_threshold_on_known_gestures():
    classes = np.array(CLASSES[:2])
    truth = np.repeat(classes[:1], 5)
    probabilities = np.array([[.91, .09]] * 4 + [[.49, .51]])
    threshold, trials = tune_threshold(truth, probabilities, classes)
    selected = trials[trials.threshold.eq(threshold)].iloc[0]
    assert selected.coverage == .8 and selected.accepted_accuracy == 1


@pytest.mark.parametrize("path", [Path("app.py"), *sorted(Path("pages").glob("*.py"))])
def test_streamlit_pages_start(path, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import src.collection
    import src.history

    monkeypatch.setattr(src.history, "PATH", tmp_path / "history.sqlite3")
    monkeypatch.setattr(src.collection, "PATH", tmp_path / "webcam.sqlite3")
    if path.name == "1_Live_Recognition.py":
        # AppTest simule le runtime, sans le gestionnaire de sessions du composant.
        import streamlit_webrtc.component
        monkeypatch.setattr(streamlit_webrtc.component, "get_this_session_info", lambda: None)
    result = AppTest.from_file(ROOT / path).run(timeout=30)
    assert not result.exception


def test_video_annotation(tmp_path):
    import io
    from types import SimpleNamespace

    import av

    from src.video import analyze_video

    class Engine:
        def predict(self, image):
            return SimpleNamespace(image=image, label=CLASSES[0], confidence=.75, milliseconds=10)

    source = tmp_path / "tiny.mp4"
    with av.open(str(source), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width = stream.height = 80
        stream.pix_fmt = "yuv420p"
        for _ in range(3):
            frame = av.VideoFrame.from_ndarray(np.zeros((80, 80, 3), np.uint8), format="bgr24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    progress = []
    video, counts, totals, latency = analyze_video(
        source.read_bytes(), source.name, Engine(), lambda ratio, count: progress.append((ratio, count))
    )
    assert counts == {CLASSES[0]: 3}
    assert totals[CLASSES[0]] == 2.25 and latency == 10
    assert progress[-1] == (1., 3)
    with av.open(io.BytesIO(video)) as output:
        assert len(list(output.decode(video=0))) == 3


def test_rgb_protocol_counts_failures_and_unknown_rejections():
    from src.collection import CONDITIONS, UNKNOWN, evaluate_rgb

    known = CLASSES[0]
    rows = pd.DataFrame({
        "model": ["svm"] * 5,
        "session": ["test"] * 5,
        "label": [known, known, known, UNKNOWN, UNKNOWN],
        "prediction": [known, "Aucune main", known, "Geste incertain", CLASSES[1]],
        **{condition: ["fixe"] * 5 for condition in CONDITIONS},
    })
    summary, breakdown = evaluate_rgb(rows)
    assert summary.loc["svm", "known_accuracy"] == pytest.approx(2 / 3)
    assert summary.loc["svm", "detection"] == .8
    assert summary.loc["svm", "unknown_rejection_given_detection"] == .5
    assert summary.loc["svm", "transitions"] == 3
    assert len(breakdown) == len(CONDITIONS)
