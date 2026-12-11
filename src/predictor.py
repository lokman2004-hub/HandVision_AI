"""Inférence à partir des métadonnées de l'expérience."""
from dataclasses import dataclass
import json
from time import perf_counter

import joblib
import numpy as np

from .config import MODELS, MODEL_NAMES
from .feature_extractor import REPRESENTATIONS, add_spatial, raw_vector
from .normalization import normalize
from .utils import draw_hand


def model_paths(name):
    if name not in (*MODEL_NAMES, "best_model"):
        raise ValueError("Modèle inconnu.")
    return MODELS / f"{name}.joblib", MODELS / (
        "model_metadata.json" if name == "best_model" else f"{name}_metadata.json")


def load_model(name):
    artifact, metadata = model_paths(name)
    if not artifact.is_file() or not metadata.is_file():
        raise FileNotFoundError(f"Artefacts indisponibles pour {name}.")
    meta = json.loads(metadata.read_text())
    model = joblib.load(artifact)
    expected = REPRESENTATIONS[meta["representation"]]
    if (tuple(meta["feature_order"]) != expected or model.n_features_in_ != len(expected)
            or list(model.classes_) != meta["classes"]):
        raise ValueError("Le modèle et ses métadonnées sont incompatibles.")
    return model, meta


@dataclass
class Prediction:
    label: str
    confidence: float | None
    probabilities: dict
    milliseconds: float
    image: np.ndarray
    hands: int


class Predictor:
    def __init__(self, detector, model, metadata, fallback_detector=None):
        self.detector = detector
        self.fallback_detector = fallback_detector
        self.model = model
        self.meta = metadata

    def predict(self, image):
        start = perf_counter()
        settings = self.meta["preprocessing"]
        # Le recadrage choisi sur IR est évalué séparément sur RGB.
        hands = self.detector.detect(image, settings["method"], settings["crop"], settings["rotations"])
        if not hands and self.fallback_detector:
            for profile in settings["fallback"]["profiles"]:
                hands = self.fallback_detector.square_fallback(image, settings["method"], profile)
                if hands:
                    break
        annotated = image.copy()
        candidates = []
        aspect = image.shape[0] / image.shape[1]
        for hand in hands:
            try:
                raw = raw_vector(hand.points)
                vector = raw
                if self.meta["representation"] != "raw":
                    vector = normalize(hand.points, hand.handedness, aspect)
                    if self.meta["representation"] == "combined":
                        vector = add_spatial(vector, raw, aspect)[0]
            except ValueError:
                continue
            draw_hand(annotated, hand.points)
            candidates.append((np.ptp(hand.points[:, :2], axis=0).prod(), vector))
        probabilities = {}
        confidence = None
        label = "Landmarks invalides" if hands else "Aucune main"
        if candidates:
            _, vector = max(candidates, key=lambda pair: pair[0])
            values = self.model.predict_proba(vector.reshape(1, -1))[0]
            probabilities = dict(zip(self.meta["classes"], map(float, values)))
            label = max(probabilities, key=probabilities.get)
            confidence = probabilities[label]
            if confidence < self.meta["threshold"]:
                label = "Geste incertain"
        return Prediction(label, confidence, probabilities, (perf_counter() - start)*1000,
                          annotated, len(hands))
