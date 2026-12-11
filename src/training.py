"""Entraînement et évaluation avec groupes de participants disjoints."""
import hashlib
import json
from importlib.metadata import version
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import CLASSES, COORDS, METRICS, MODELS, PROCESSED, SEED, SPLITS
from .extraction import load_index

from .feature_extractor import REPRESENTATIONS, add_spatial


def check_splits(frames):
    actual = frames.subject_id.map({s: group for group, ids in SPLITS.items() for s in ids})
    if not actual.equals(frames.split) or actual.isna().any():
        raise ValueError("Séparation par participant incohérente.")
    nonempty = frames[frames.digest.fillna("").ne("")]
    collisions = nonempty.groupby("digest").split.nunique()
    return set(collisions[collisions > 1].index)


def load_features():
    types = {"subject_id": str, "digest": str}
    raw = pd.read_csv(PROCESSED / "landmarks_raw.csv", dtype=types)
    normalized = pd.read_csv(PROCESSED / "landmarks_normalized.csv", dtype=types)
    failures = pd.read_csv(PROCESSED / "failed_detections.csv", dtype=types)
    keys = ["subject_id", "label", "split", "image_path", "digest", "aspect", "handedness"]
    if not raw[keys].equals(normalized[keys]):
        raise ValueError("Les CSV de caractéristiques ne sont pas alignés.")
    all_frames = pd.concat([raw[keys], failures[keys]], ignore_index=True)
    if all_frames.image_path.duplicated().any() or set(all_frames.image_path) != set(load_index().image_path):
        raise ValueError("Extraction incomplète ou lignes dupliquées.")
    collisions = check_splits(all_frames)
    if collisions:
        all_frames.loc[all_frames.digest.isin(collisions), keys].to_csv(
            METRICS / "cross_split_duplicates.csv", index=False)
        raise ValueError("Doublons exacts inter-ensembles, voir cross_split_duplicates.csv.")
    features = {name: frame[list(COORDS)].to_numpy()
                for name, frame in (("raw", raw), ("normalized", normalized))}
    features["combined"] = add_spatial(features["normalized"], features["raw"], raw.aspect)
    if not all(np.isfinite(matrix).all() for matrix in features.values()):
        raise ValueError("Valeurs non finies dans les caractéristiques.")
    return raw, failures, features


def coverage_check(frame, failures):
    # Critère méthodologique explicite, appliqué aux groupes de développement.
    totals = pd.concat([frame, failures]).groupby(["split", "label"]).size()
    rates = frame.groupby(["split", "label"]).size().div(totals).fillna(0)
    rates.rename("coverage").to_csv(METRICS / "training_coverage.csv")
    minimum = rates.loc[["train", "validation"]].min()
    if minimum < 0.50:
        raise ValueError(
            f"Couverture minimale train/validation par classe : {minimum:.1%}, sous le seuil de 50 %."
        )


def estimator_grid(name):
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(cache_size=256, random_state=SEED)), [
            {"svc__kernel": ["linear"], "svc__C": [0.1, 1]},
            {"svc__kernel": ["rbf"], "svc__C": [1, 10], "svc__gamma": ["scale", 0.01]},
        ]
    return RandomForestClassifier(random_state=SEED, n_jobs=1), [
        {"n_estimators": [80, 150], "max_depth": [None, 16], "min_samples_split": [2],
         "min_samples_leaf": [1], "max_features": ["sqrt"]},
        {"n_estimators": [120], "max_depth": [None], "min_samples_split": [6],
         "min_samples_leaf": [2, 4], "max_features": ["sqrt", 0.5]},
    ]


def metrics_for(truth, predictions):
    summary = classification_report(truth, predictions, labels=CLASSES, output_dict=True,
                                    zero_division=0)
    macro, weighted = summary["macro avg"], summary["weighted avg"]
    return {"accuracy": accuracy_score(truth, predictions), "precision_macro": macro["precision"],
            "recall_macro": macro["recall"], "f1_macro": macro["f1-score"],
            "f1_weighted": weighted["f1-score"]}, summary


def save_breakdown(stem, truth, predictions):
    metrics, report = metrics_for(truth, predictions)
    (METRICS / f"{stem}_classification.json").write_text(json.dumps(report, indent=2))
    # Inclut le rejet, ou l'échec de détection, comme colonne et ligne explicites.
    labels = list(CLASSES) + sorted(set(predictions) - set(CLASSES))
    pd.DataFrame(confusion_matrix(truth, predictions, labels=labels),
                 index=labels, columns=labels).to_csv(METRICS / f"{stem}_confusion.csv")
    return metrics


def tune_threshold(truth, probabilities, classes):
    scores = probabilities.max(axis=1)
    predictions = classes[probabilities.argmax(axis=1)]
    rows = []
    for threshold in (0., 0.35, 0.50, 0.65, 0.80, 0.90):
        accepted = scores >= threshold
        result = np.where(accepted, predictions, "Rejet")
        metrics, _ = metrics_for(truth, result)
        rows.append({"threshold": threshold, "coverage": accepted.mean(),
                     "accepted_accuracy": (predictions[accepted] == truth[accepted]).mean()
                     if accepted.any() else None, **metrics})
    trials = pd.DataFrame(rows)
    candidates = trials[trials.coverage >= 0.80]
    threshold = candidates.sort_values(["accepted_accuracy", "coverage"], ascending=False).iloc[0].threshold
    return float(threshold), trials


def digest_features():
    digest = hashlib.sha256()
    for filename in ("landmarks_raw.csv", "landmarks_normalized.csv", "failed_detections.csv",
                     "extraction_settings.json"):
        with (PROCESSED / filename).open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def train(name):
    frame, failures, features = load_features()
    coverage_check(frame, failures)
    train_mask, val_mask = frame.split.eq("train"), frame.split.eq("validation")
    labels = frame.loc[train_mask, "label"].to_numpy()
    groups = frame.loc[train_mask, "subject_id"]
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = list(splitter.split(np.zeros(len(labels)), labels, groups))
    for fit, check in folds:
        if set(labels[fit]) != set(CLASSES) or set(labels[check]) != set(CLASSES):
            raise ValueError("Un pli groupé ne contient pas les dix classes.")
    start = perf_counter()
    trials = []
    for representation, matrix in features.items():
        model, grid = estimator_grid(name)
        search = GridSearchCV(model, grid, cv=folds, scoring="f1_macro", n_jobs=2,
                              error_score="raise", refit=False)
        search.fit(matrix[train_mask], labels)
        trials.append((representation, search))
    representation, search = max(trials, key=lambda trial: trial[1].best_score_)
    pd.concat([pd.DataFrame(candidate.cv_results_).assign(representation=key)
               for key, candidate in trials]).to_csv(METRICS / f"{name}_cv.csv", index=False)
    estimator, _ = estimator_grid(name)
    estimator.set_params(**search.best_params_)
    x = features[representation]
    # Sigmoïdes entraînées sur des prédictions hors pli, puis estimateur réajusté sur train.
    model = CalibratedClassifierCV(estimator, method="sigmoid", cv=folds, ensemble=False)
    model.fit(x[train_mask], labels)
    train_seconds = perf_counter() - start
    start = perf_counter()
    probabilities = model.predict_proba(x[val_mask])
    inference_ms = 1000 * (perf_counter() - start) / val_mask.sum()
    truth = frame.loc[val_mask, "label"].to_numpy()
    threshold, threshold_trials = tune_threshold(truth, probabilities, model.classes_)
    threshold_trials.to_csv(METRICS / f"{name}_threshold_validation.csv", index=False)
    predicted = model.classes_[probabilities.argmax(axis=1)]
    val = save_breakdown(f"{name}_validation", truth, predicted)
    rejected = probabilities.max(axis=1) < threshold
    failed_validation = failures.loc[failures.split.eq("validation"), "label"].to_numpy()
    val_system = save_breakdown(
        f"{name}_validation_system",
        np.concatenate((truth, failed_validation)),
        np.concatenate((np.where(rejected, "Rejet", predicted),
                        np.repeat("Échec MediaPipe", len(failed_validation)))),
    )
    artifact = MODELS / f"{name}.joblib"
    joblib.dump(model, artifact, compress=3)
    meta = {
        "name": name, "classes": model.classes_.tolist(),
        "feature_order": list(REPRESENTATIONS[representation]), "representation": representation,
        "normalization": "aucune" if representation == "raw" else "poignet, aspect, paume, miroir",
        "preprocessing": json.loads((PROCESSED / "extraction_settings.json").read_text()),
        "hyperparameters": search.best_params_, "threshold": threshold, "validation": val, "validation_system": val_system,
        "cv_f1_macro": search.best_score_, "training_seconds": train_seconds,
        "inference_ms_per_sample": inference_ms, "bytes": artifact.stat().st_size,
        "feature_digest": digest_features(),
        "versions": {p: version(p) for p in ("scikit-learn", "mediapipe", "numpy", "opencv-python")},
    }
    if name == "random_forest":
        forest = model.calibrated_classifiers_[0].estimator
        pd.DataFrame({"feature": meta["feature_order"],
                      "importance": forest.feature_importances_}).sort_values(
            "importance", ascending=False).to_csv(METRICS / "random_forest_importance.csv", index=False)
    (MODELS / f"{name}_metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def evaluate():
    frame, failures, features = load_features()
    metadata = [json.loads((MODELS / f"{name}_metadata.json").read_text())
                for name in ("svm", "random_forest")]
    fingerprint = digest_features()
    if any(meta["feature_digest"] != fingerprint for meta in metadata):
        raise ValueError("Les modèles et les caractéristiques ne proviennent pas de la même extraction.")
    # À moins d'un point de F1 du meilleur, départage par latence mesurée.
    best_f1 = max(meta["validation_system"]["f1_macro"] for meta in metadata)
    winner = min((meta for meta in metadata if meta["validation_system"]["f1_macro"] >= best_f1 - 0.01),
                 key=lambda meta: meta["inference_ms_per_sample"])
    mask = frame.split.eq("test")
    failed_test = failures[failures.split.eq("test")]
    rows, all_predictions = [], []
    for meta in metadata:
        name = meta["name"]
        model = joblib.load(MODELS / f"{name}.joblib")
        detected = frame.loc[mask, ["image_path", "subject_id", "label"]].copy()
        start = perf_counter()
        probabilities = model.predict_proba(features[meta["representation"]][mask])
        elapsed = 1000 * (perf_counter() - start) / len(detected)
        predicted = model.classes_[probabilities.argmax(axis=1)]
        detected["confidence"] = probabilities.max(axis=1)
        detected["prediction"] = np.where(detected.confidence >= meta["threshold"], predicted, "Rejet")
        detected["status"] = np.where(detected.prediction.eq("Rejet"), "rejected", "ok")
        missed = failed_test[["image_path", "subject_id", "label", "status"]].assign(
            prediction="Échec MediaPipe", confidence=np.nan)
        full = pd.concat([detected, missed], ignore_index=True).assign(model=name)
        conditional = save_breakdown(f"{name}_test_detected", detected.label, predicted)
        system = save_breakdown(f"{name}_test_system", full.label, full.prediction)
        row = dict(model=name, selected=name == winner["name"],
                   detection_rate=len(detected)/len(full), test_images=len(full),
                   detection_failures=len(missed), rejected=int(detected.status.eq("rejected").sum()),
                   training_seconds=meta["training_seconds"], test_inference_ms=elapsed, bytes=meta["bytes"])
        for scope, values in (("validation", meta["validation"]), ("validation_system", meta["validation_system"]),
                              ("detected", conditional), ("system", system)):
            row.update({f"{scope}_{key}": value for key, value in values.items()})
        rows.append(row)
        all_predictions.append(full)
        if row["selected"]:
            joblib.dump(model, MODELS / "best_model.joblib", compress=3)
            winner["test"] = row
    comparison = pd.DataFrame(rows)
    comparison.to_csv(METRICS / "model_comparison.csv", index=False)
    pd.concat(all_predictions).to_csv(METRICS / "test_predictions.csv", index=False)
    (MODELS / "model_metadata.json").write_text(json.dumps(winner, indent=2))
    return comparison
