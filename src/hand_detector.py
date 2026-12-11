from dataclasses import dataclass
from threading import Lock

import cv2
import mediapipe as mp
import numpy as np

from .config import LANDMARKER
from .preprocessing import foreground_crop, preprocess


@dataclass
class Hand:
    points: np.ndarray
    handedness: str


class HandDetector:
    def __init__(self, path=LANDMARKER, num_hands=2, confidence=0.5):
        if not path.is_file():
            raise FileNotFoundError(f"Modèle MediaPipe absent : {path.name}")
        vision = mp.tasks.vision
        self.task = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(path),
                                                  delegate=mp.tasks.BaseOptions.Delegate.CPU),
                num_hands=num_hands,
                min_hand_detection_confidence=confidence,
                min_hand_presence_confidence=confidence,
            )
        )
        self.lock = Lock()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.task.close()

    def square_fallback(self, image, method, profile):
        rgb = preprocess(image, method)
        height, width = rgb.shape[:2]
        region, (left, top) = foreground_crop(rgb)
        rh, rw = region.shape[:2]
        scale, gamma, angles = profile
        size = 224
        zoom = size * scale / max(rh, rw)
        center = (left + rw / 2, top + rh / 2)
        if gamma != 1:
            lut = np.round((np.arange(256) / 255) ** gamma * 255).astype(np.uint8)
            rgb = cv2.LUT(rgb, lut)
        for angle in angles:
            matrix = cv2.getRotationMatrix2D(center, angle, zoom)
            matrix[:, 2] += np.array([size / 2, size / 2]) - center
            transformed = cv2.warpAffine(rgb, matrix, (size, size))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=transformed)
            with self.lock:
                result = self.task.detect(mp_image)
            if result.hand_landmarks:
                inverse = cv2.invertAffineTransform(matrix)
                hands = []
                for index, landmarks in enumerate(result.hand_landmarks):
                    coordinates = np.array([(p.x, p.y, p.z) for p in landmarks])
                    xy = (size * coordinates[:, :2]) @ inverse[:, :2].T + inverse[:, 2]
                    coordinates[:, :2] = xy / (width, height)
                    coordinates[:, 2] *= size / (zoom * width)
                    categories = result.handedness[index] if index < len(result.handedness) else []
                    hands.append(Hand(coordinates, categories[0].category_name if categories else ""))
                return hands
        return []

    def detect(self, image, method="standard", crop=False, rotations=(), fallback=None):
        rgb = preprocess(image, method)
        height, width = rgb.shape[:2]
        region, (x, y) = foreground_crop(rgb) if crop else (rgb, (0, 0))
        for rotation in (0, *rotations):
            transformed = np.ascontiguousarray(np.rot90(region, rotation)) if rotation else region
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=transformed)
            with self.lock:
                result = self.task.detect(mp_image)
            if result.hand_landmarks:
                break
        if not result.hand_landmarks and fallback:
            return self.square_fallback(image, method, fallback)
        rh, rw = region.shape[:2]
        hands = []
        for index, landmarks in enumerate(result.hand_landmarks):
            points = np.array([(p.x, p.y, p.z) for p in landmarks])
            px, py, pz = points.T.copy()
            if rotation == 1:
                points = np.column_stack((1 - py, px, pz * rh / rw))
            elif rotation == 2:
                points = np.column_stack((1 - px, 1 - py, pz))
            elif rotation == 3:
                points = np.column_stack((py, 1 - px, pz * rh / rw))
            points = (points * (rw, rh, rw) + (x, y, 0)) / (width, height, width)
            categories = result.handedness[index] if index < len(result.handedness) else []
            hands.append(Hand(points, categories[0].category_name if categories else ""))
        return hands
