import numpy as np

from .feature_extractor import points_array


def normalize(points, handedness, aspect=1.0):
    """Centre au poignet, corrige l'aspect et ramène la paume à une taille unitaire."""
    if not np.isfinite(aspect) or aspect <= 0:
        raise ValueError("Rapport hauteur/largeur invalide.")
    coordinates = points_array(points)
    centered = coordinates - coordinates[0]
    centered[:, 1] *= aspect
    scale = np.linalg.norm(centered[[5, 9, 13, 17]], axis=1).mean()
    if scale < 1e-8:
        raise ValueError("Taille de paume nulle.")
    if handedness == "Left":
        centered[:, 0] *= -1
    return (centered / scale).reshape(63)
