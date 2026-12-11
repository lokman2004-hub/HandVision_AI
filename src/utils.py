import cv2
import numpy as np

CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
          (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (17, 0))


def draw_hand(image, points):
    h, w = image.shape[:2]
    pixels = np.clip(points[:, :2], 0, 1) * (w - 1, h - 1)
    pixels = pixels.astype(np.int32)
    for chain in CHAINS:
        cv2.polylines(image, [pixels[list(chain)]], False, (249, 212, 45), 2, cv2.LINE_AA)
    for point in pixels:
        cv2.circle(image, tuple(point), 3, (255, 245, 224), -1, cv2.LINE_AA)
    return image
