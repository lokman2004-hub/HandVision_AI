"""Reproduit les essais de secours sur les seuls sujets d’entraînement."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import cv2
import pandas as pd

from .config import METRICS, PROCESSED, ROOT, SEED
from .extraction import FALLBACK_SETTINGS, load_index
from .hand_detector import HandDetector

ANGLES = FALLBACK_SETTINGS["profiles"][0][2]
PROFILES = {
    "square": ("standard", .1, (.75, 1., ANGLES)),
    "dark": ("standard", .1, (.75, 1.8, ANGLES)),
    "wide": ("standard", .1, (.53, 1.2, ANGLES)),
    "clahe": ("clahe", .075, (.75, 1., ANGLES)),
    "low": ("standard", .035, FALLBACK_SETTINGS["profiles"][0]),
    "low_wide": ("standard", .035, FALLBACK_SETTINGS["profiles"][1]),
}


def compare():
    index = load_index()
    sample = index[index.split.eq("train")].groupby(["subject_id", "label"]).sample(n=8, random_state=SEED)
    with closing(sqlite3.connect(PROCESSED / "extraction.sqlite3")) as db:
        attempts = pd.read_sql("SELECT path, status FROM frames", db)
        if len(attempts) != len(index):
            raise ValueError("Exécuter l’extraction avant de reproduire les essais de secours.")
        has_fallback = db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='fallback_attempts'").fetchone()
        rescued = pd.read_sql("SELECT path FROM fallback_attempts", db).path if has_fallback else []
    missed = set(attempts.loc[attempts.status.eq("no_hand"), "path"]) | set(rescued)
    sample = sample[sample.image_path.isin(missed)]

    def run(candidate):
        name, (method, confidence, profile) = candidate
        rows = []
        with HandDetector(num_hands=1, confidence=confidence) as detector:
            for row in sample.itertuples():
                pixels = cv2.imread(str(ROOT / row.image_path))
                hands = [] if pixels is None else detector.square_fallback(pixels, method, profile)
                rows.append((name, row.label, row.subject_id, row.image_path, bool(hands)))
        return rows

    with ThreadPoolExecutor(max_workers=3) as workers:
        rows = [row for profile in workers.map(run, PROFILES.items()) for row in profile]
    results = pd.DataFrame(rows, columns=["profile", "label", "subject_id", "image_path", "detected"])
    results[results.profile.isin(["square", "dark", "wide"])].to_csv(
        METRICS / "detection_fallback_pilot.csv", index=False)
    results[results.profile.isin(["clahe", "low", "low_wide"])].to_csv(
        METRICS / "detection_low_confidence_pilot.csv", index=False)
    return results


if __name__ == "__main__":
    print(compare().groupby(["profile", "label"]).detected.agg(["sum", "size"]).to_string())
