"""Figures reproductibles des expériences HandVision."""
import cv2
import matplotlib.pyplot as plt

from .config import COORDS, FIGURES, ROOT
from .utils import draw_hand


def save_figure(fig, filename):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=140, bbox_inches="tight")


def image_grid(examples, filename, landmarks=False):
    if examples.empty:
        return
    rows = (len(examples) + 2) // 3
    fig, grid = plt.subplots(rows, 3, figsize=(12, 2.8 * rows), squeeze=False)
    for axis in grid.flat:
        axis.axis("off")
    for axis, (_, row) in zip(grid.flat, examples.iterrows()):
        frame = cv2.imread(str(ROOT / row.image_path))
        if frame is None:
            continue
        if landmarks:
            draw_hand(frame, row[list(COORDS)].to_numpy(dtype=float).reshape(21, 3))
        axis.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        title = f"{row.label} · {row.subject_id}"
        if "prediction" in row:
            title += f"\n→ {row.prediction}"
        axis.set_title(title, fontsize=9)
    save_figure(fig, filename)
    plt.show()
