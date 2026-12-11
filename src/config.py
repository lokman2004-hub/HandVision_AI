from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
CUSTOM = ROOT / "data/custom"
MODELS = ROOT / "models"
LANDMARKER = MODELS / "hand_landmarker.task"
METRICS = ROOT / "reports/metrics"
FIGURES = ROOT / "reports/figures"
CLASSES = (
    "01_palm", "02_l", "03_fist", "04_fist_moved", "05_thumb",
    "06_index", "07_ok", "08_palm_moved", "09_c", "10_down",
)
SPLITS = {"train": tuple(f"{i:02d}" for i in range(7)),
          "validation": ("07",), "test": ("08", "09")}
SEED = 42
COORDS = tuple(f"{axis}{i:02d}" for i in range(21) for axis in "xyz")
MODEL_NAMES = {"svm": "SVM", "random_forest": "Random Forest"}
