import cv2
import numpy as np


def decode_image(content):
    """Décode une image téléversée et signale les fichiers illisibles."""
    try:
        image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError("Ce fichier ne contient pas une image lisible.") from error
    if image is None:
        raise ValueError("Ce fichier ne contient pas une image lisible.")
    return image


def preprocess(image, method="standard"):
    """Convertit une image BGR uint8 en RGB pour MediaPipe."""
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or not image.size):
        raise ValueError("Image BGR 8 bits invalide.")
    if method == "standard":
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if method == "histogram":
        gray = cv2.equalizeHist(gray)
    elif method == "clahe":
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    else:
        raise ValueError(f"Prétraitement inconnu : {method}")
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def foreground_crop(rgb):
    """Recadre le premier plan clair sur un fond sombre, avec une marge."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return rgb, (0, 0)
    x, y, w, h, area = stats[1:][stats[1:, 4].argmax()]
    if area < 128 or area > 0.65 * gray.size:
        return rgb, (0, 0)
    margin = round(max(w, h) * 0.2)
    left, top = max(0, x - margin), max(0, y - margin)
    return np.ascontiguousarray(rgb[top:y+h+margin, left:x+w+margin]), (left, top)


def limit_frame(frame, max_width=960):
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    return cv2.resize(frame, (max_width, max(1, round(height * max_width / width))),
                      interpolation=cv2.INTER_AREA)
