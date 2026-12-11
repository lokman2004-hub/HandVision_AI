import numpy as np

from .config import COORDS


def points_array(points):
    values = np.asarray(points, dtype=float)
    if values.shape != (21, 3) or not np.isfinite(values).all():
        raise ValueError("21 points XYZ finis sont attendus.")
    return values


def raw_vector(points):
    return points_array(points).reshape(63)


SPATIAL = ("wrist_x", "wrist_y", "palm_size")
REPRESENTATIONS = {"raw": COORDS, "normalized": COORDS, "combined": COORDS + SPATIAL}


def add_spatial(normalized, raw, aspect):
    points = np.asarray(raw).reshape(-1, 21, 3)
    centered = points[:, [5, 9, 13, 17]] - points[:, :1]
    centered[:, :, 1] *= np.asarray(aspect).reshape(-1, 1)
    size = np.linalg.norm(centered, axis=2).mean(axis=1)
    return np.column_stack((np.atleast_2d(normalized), points[:, 0, :2], size))


