"""Mesure de couverture et extraction reprenable sur Leap Motion."""
import hashlib
import json
import sqlite3
from time import perf_counter
from contextlib import closing, ExitStack
from concurrent.futures import ThreadPoolExecutor
from threading import local

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .config import CLASSES, COORDS, LANDMARKER, METRICS, PROCESSED, ROOT, SEED, SPLITS
from .feature_extractor import raw_vector
from .hand_detector import HandDetector
from .normalization import normalize

KEYS = ["subject_id", "label", "image_path"]
CANDIDATES = {"reference": (False, 0.5, ()), "crop": (True, 0.5, ()),
              "crop_035": (True, 0.35, ()), "crop_020": (True, 0.2, ()),
              "rotations_020": (True, 0.2, (1, 3, 2)), "rotations_010": (True, 0.1, (1, 3, 2))}


# Retenus sur la récupération des échecs du pilote d’entraînement.
FALLBACK_SETTINGS = {
    "confidence": 0.035,
    "profiles": [
        [0.75, 1.0, [0, 45, -45, 90, -90, 135, -135, 180]],
        [0.55, 1.2, [0, 45, -45, 90, -90, 135, -135, 180]],
    ],
}


def load_index():
    index = pd.read_csv(PROCESSED / "dataset_index.csv", dtype=str)
    # Reconstruit le chemin portable à partir des clés, y compris pour l'ancien index.
    names = index.image_path.str.replace(chr(92), "/", regex=False).str.rsplit("/", n=1).str[-1]
    index["image_path"] = "data/raw/leapGestRecog/" + index.subject_id + "/" + index.label + "/" + names
    index["split"] = index.subject_id.map({s: k for k, values in SPLITS.items() for s in values})
    if len(index) != 20_000 or index.image_path.isna().any() or index.image_path.duplicated().any():
        raise ValueError("L’index doit contenir 20 000 chemins uniques.")
    counts = index.groupby(["subject_id", "label"]).size()
    if (index.split.isna().any() or set(index.label) != set(CLASSES)
            or len(counts) != 100 or not counts.eq(200).all()):
        raise ValueError("Les cent couples participant et geste doivent contenir 200 images chacun.")
    return index


def pilot(index, method):
    """Compare les variantes sur les seuls participants d'entraînement."""
    sample = (index[index.split == "train"].groupby(["subject_id", "label"])
              .sample(n=8, random_state=SEED))
    outcomes = []
    for name, (crop, confidence, rotations) in CANDIDATES.items():
        with HandDetector(num_hands=1, confidence=confidence) as detector:
            for row in tqdm(sample.itertuples(), total=len(sample), desc=name):
                image = cv2.imread(str(ROOT / row.image_path))
                detected = image is not None and bool(detector.detect(image, method, crop, rotations))
                outcomes.append((name, row.subject_id, row.label, detected))
    results = pd.DataFrame(outcomes, columns=["variant", "subject_id", "label", "detected"])
    results.to_csv(METRICS / "detection_pilot.csv", index=False)
    rates = results.groupby(["variant", "label"]).detected.mean().unstack()
    return max(rates.index, key=lambda name: (rates.loc[name].min(), rates.loc[name].mean()))


def process_frame(path, detector, settings, rescue=False):
    start = perf_counter()
    digest, status, side, aspect, raw, normalized = "", "unreadable", "", None, None, None
    try:
        content = (ROOT / path).read_bytes()
    except OSError:
        content = b""
    if content:
        try:
            image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            image = None
        digest = hashlib.sha256(content).hexdigest()
        if image is not None:
            status = "no_hand"
            if rescue:
                hands = []
                for profile in settings["fallback"]["profiles"]:
                    hands = detector.square_fallback(image, settings["method"], profile)
                    if hands:
                        break
            else:
                hands = detector.detect(image, settings["method"], settings["crop"], settings["rotations"])
            if hands:
                hand = hands[0]
                side = hand.handedness
                aspect = image.shape[0] / image.shape[1]
                try:
                    raw = json.dumps(raw_vector(hand.points).tolist())
                    normalized = json.dumps(normalize(hand.points, side, aspect).tolist())
                    status = "ok"
                except ValueError:
                    status = "invalid_landmarks"
    return path, digest, status, side, aspect, raw, normalized, perf_counter() - start


def run_pass(db, paths, settings, workers, initial=0, rescue=False):
    if len(paths) == 0:
        return
    started = perf_counter()
    confidence = settings["fallback"]["confidence"] if rescue else settings["confidence"]
    with ExitStack() as resources:
        detectors = [resources.enter_context(HandDetector(num_hands=1, confidence=confidence))
                     for _ in range(workers)]
        if workers == 1:
            results = (process_frame(path, detectors[0], settings, rescue) for path in paths)
        else:
            workspace = local()

            def initialize():
                workspace.detector = detectors.pop()

            executor = resources.enter_context(ThreadPoolExecutor(workers, initializer=initialize))

            def process(path):
                return process_frame(path, workspace.detector, settings, rescue)

            results = executor.map(process, paths)
        description = "Détection de secours" if rescue else "Extraction"
        for i, row in enumerate(tqdm(results, desc=description, initial=initial,
                                      total=initial + len(paths)), 1):
            if rescue:
                path, digest, status, side, aspect, raw, normalized, seconds = row
                db.execute("INSERT OR IGNORE INTO fallback_attempts VALUES (?)", (path,))
                db.execute("""UPDATE frames SET digest=?, status=?, handedness=?, aspect=?,
                              raw=?, normalized=?, seconds=seconds+? WHERE path=?""",
                           (digest, status, side, aspect, raw, normalized, seconds, path))
            else:
                db.execute("INSERT OR IGNORE INTO frames VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row)
            if i % 100 == 0:
                db.commit()
        db.execute("INSERT INTO run_timing VALUES (?, ?, ?)",
                   (description, len(paths), perf_counter() - started))
        db.commit()


def extract(workers=1):
    index = load_index()
    method = pd.read_csv(METRICS / "preprocessing_results.csv").sort_values(
        "detection_rate", ascending=False).iloc[0].method
    settings_file = PROCESSED / "extraction_settings.json"
    if settings_file.exists():
        settings = json.loads(settings_file.read_text())
    else:
        variant = pilot(index, method)
        crop, confidence, rotations = CANDIDATES[variant]
        settings = dict(method=method, crop=crop, confidence=confidence, variant=variant,
                        rotations=rotations,
                        landmarker_sha256=hashlib.sha256(LANDMARKER.read_bytes()).hexdigest())
        settings_file.write_text(json.dumps(settings, indent=2))
    if "fallback" not in settings:
        settings["fallback"] = FALLBACK_SETTINGS
        settings_file.write_text(json.dumps(settings, indent=2))
    if settings["landmarker_sha256"] != hashlib.sha256(LANDMARKER.read_bytes()).hexdigest():
        raise ValueError("Le modèle MediaPipe a changé depuis le début de l’extraction.")
    with closing(sqlite3.connect(PROCESSED / "extraction.sqlite3")) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS run_timing (
            phase TEXT, frames INTEGER, wall_seconds REAL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS frames (
            path TEXT PRIMARY KEY, digest TEXT, status TEXT, handedness TEXT,
            aspect REAL, raw TEXT, normalized TEXT, seconds REAL)""")
        done = {path for (path,) in db.execute("SELECT path FROM frames")}
        run_pass(db, index.loc[~index.image_path.isin(done), "image_path"], settings, workers,
                 initial=len(done))
        db.execute("CREATE TABLE IF NOT EXISTS fallback_attempts (path TEXT PRIMARY KEY)")
        rescue = pd.read_sql("""SELECT path FROM frames WHERE status = 'no_hand'
                               AND path NOT IN (SELECT path FROM fallback_attempts)
                               ORDER BY path""", db)
        run_pass(db, rescue.path, settings, workers, rescue=True)
        frames = pd.read_sql("SELECT * FROM frames", db).rename(columns={"path": "image_path"})
    frames = index.merge(frames, on="image_path", validate="one_to_one")
    valid = frames[frames.status == "ok"]
    meta = KEYS + ["split", "digest", "handedness", "aspect"]
    for field in ("raw", "normalized"):
        values = pd.DataFrame(valid[field].map(json.loads).tolist(), columns=list(COORDS))
        pd.concat([valid[meta].reset_index(drop=True), values], axis=1).to_csv(
            PROCESSED / f"landmarks_{field}.csv", index=False)
    frames.loc[frames.status != "ok", meta + ["status"]].to_csv(
        PROCESSED / "failed_detections.csv", index=False)
    frames["detected"] = frames.status.eq("ok")
    summaries = []
    for group in (None, "label", "subject_id", "split"):
        subsets = frames.groupby(group) if group else [("all", frames)]
        for name, subset in subsets:
            summaries.append(dict(group=group or "global", value=name, total=len(subset),
                                  detected=int(subset.detected.sum()), rate=subset.detected.mean(),
                                  seconds=subset.seconds.sum()))
    summary = pd.DataFrame(summaries)
    summary.to_csv(METRICS / "feature_extraction_results.csv", index=False)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    options = parser.parse_args()
    print(extract(workers=options.workers).to_string(index=False))
