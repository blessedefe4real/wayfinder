"""The report's detector: colour thresholding (OpenCV-style HSV inRange), then the
biggest blob's centre column xc. Thresholds are tuned on clean, evenly lit images."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .render import CARD_HSV


def rgb_to_hsv(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mx, mn = img.max(-1), img.min(-1)
    d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0)
    return h, s, mx


@dataclass
class ColourThresholdDetector:
    hue_tol: float = 0.04         # +/- around the card hue (fraction of the colour wheel)
    s_min: float = 0.55
    v_min: float = 0.45
    min_pixels: int = 3
    name: str = "Colour threshold (report)"

    def mask(self, img):
        h, s, v = rgb_to_hsv(img)
        dh = np.abs((h - CARD_HSV[0] + 0.5) % 1.0 - 0.5)
        return (dh < self.hue_tol) & (s > self.s_min) & (v > self.v_min)

    def detect(self, img):
        """Returns xc (pixels) of the largest blob, or None. Blobs are runs of adjacent
        image columns that contain mask pixels (a 1-D stand-in for cv2.findContours)."""
        m = self.mask(img)
        cols = m.sum(0)
        best, best_area, start = None, 0, None
        for j in range(len(cols) + 1):
            on = j < len(cols) and cols[j] > 0
            if on and start is None:
                start = j
            if not on and start is not None:
                area = cols[start:j].sum()
                if area > best_area:
                    best_area = area
                    best = (np.arange(start, j) * cols[start:j]).sum() / area + 0.5
                start = None
        return best if best_area >= self.min_pixels else None
