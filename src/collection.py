"""Évaluation indépendante sur webcam, y compris les échecs et gestes inconnus."""
from contextlib import closing
from datetime import datetime, timezone
from itertools import groupby
import json
import sqlite3

import numpy as np
import pandas as pd

from .config import CLASSES, COORDS, CUSTOM
from .feature_extractor import raw_vector
from .normalization import normalize
from .temporal_smoothing import TemporalSmoothing

PATH = CUSTOM / "webcam.sqlite3"
UNKNOWN = "Inconnu"
CONDITIONS = ["lighting", "background", "distance", "side", "orientation"]


def connect():
    PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(PATH)
    db.execute("""CREATE TABLE IF NOT EXISTS captures (
      timestamp TEXT, label TEXT, session TEXT, lighting TEXT, background TEXT,
      distance TEXT, side TEXT, orientation TEXT, detected INTEGER, handedness TEXT,
      aspect REAL, raw TEXT, normalized TEXT, model TEXT, prediction TEXT, confidence REAL
    )""")
    return db


def capture(image, expected, session, conditions, detector, engine=None):
    aspect = image.shape[0] / image.shape[1]
    hands = detector.detect(image)
    raw, normalized, handedness = None, None, ""
    if hands:
        hand = max(hands, key=lambda h: np.ptp(h.points[:, :2], axis=0).prod())
        handedness = hand.handedness
        try:
            raw = json.dumps(raw_vector(hand.points).tolist())
            normalized = json.dumps(normalize(hand.points, handedness, aspect).tolist())
        except ValueError:
            raw = None
    result = engine.predict(image) if engine else None
    row = (datetime.now(timezone.utc).isoformat(), expected, session, *conditions,
           int(normalized is not None), handedness, aspect, raw, normalized,
           engine.meta["name"] if engine else None, result.label if result else None,
           result.confidence if result else None)
    with closing(connect()) as db, db:
        db.execute("INSERT INTO captures VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)


def read_captures():
    with closing(connect()) as db:
        frame = pd.read_sql_query("SELECT * FROM captures ORDER BY timestamp", db)
    for kind in ("raw", "normalized"):
        vectors = [json.loads(value) if value else [None] * 63 for value in frame.pop(kind)]
        values = pd.DataFrame(vectors, columns=[f"{kind}_{axis}" for axis in COORDS])
        frame = pd.concat([frame, values], axis=1)
    return frame


def evaluate_rgb(frame):
    preds = frame[frame.model.notna()].copy()
    if preds.empty:
        return pd.DataFrame(), pd.DataFrame()
    preds["known"] = preds.label.isin(CLASSES)
    preds["rejected"] = preds.prediction.eq("Geste incertain")
    preds["operational_detection"] = ~preds.prediction.isin(["Aucune main", "Landmarks invalides"])
    preds["correct"] = preds.prediction.eq(preds.label)
    known = preds[preds.known].groupby("model").correct.mean().rename("known_accuracy")
    unknown = preds[~preds.known & preds.operational_detection].groupby("model").rejected.mean().rename(
        "unknown_rejection_given_detection")
    switch_rows = []
    for (model, session), rows in preds.groupby(["model", "session"]):
        if not session:
            continue
        # Compare uniquement les captures consécutives du même geste et des mêmes conditions.
        keys = ["label", *CONDITIONS]
        for _, run in groupby(rows.to_dict("records"), key=lambda row: tuple(row[k] for k in keys)):
            sequence = [row["prediction"] for row in run]
            if len(sequence) > 1:
                smoother = TemporalSmoothing()
                stable = [smoother.update(label) for label in sequence]
                switch_rows.append((model, session, len(sequence) - 1,
                                    sum(a != b for a, b in zip(sequence, sequence[1:])),
                                    sum(a != b for a, b in zip(stable, stable[1:]))))
    stability = pd.DataFrame(switch_rows, columns=["model", "session", "transitions", "changes", "smoothed_changes"])
    by_condition = pd.concat([
        preds.groupby(["model", field]).agg(samples=("label", "size"),
                                           detection=("operational_detection", "mean"),
                                           known_samples=("known", "sum"), correct=("correct", "sum"))
        .rename_axis(["model", "value"]).reset_index().assign(condition=field)
        for field in CONDITIONS
    ])
    by_condition["known_accuracy"] = by_condition.correct.div(by_condition.known_samples.where(
        by_condition.known_samples.gt(0)))
    global_rates = preds.groupby("model").agg(samples=("label", "size"),
                                             detection=("operational_detection", "mean"))
    timing = stability.groupby("model")[["changes", "smoothed_changes", "transitions"]].sum()
    timing["change_rate"] = timing.changes / timing.transitions
    timing["smoothed_change_rate"] = timing.smoothed_changes / timing.transitions
    return global_rates.join([known, unknown, timing]), by_condition
