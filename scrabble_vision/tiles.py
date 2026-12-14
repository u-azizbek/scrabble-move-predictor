"""Decide which squares hold a tile and cut out the letter printed on each tile."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .board_detector import GRID_SIZE, WarpedBoard

GLYPH_SIZE = 24          # side of the normalised letter image fed to the classifier
INK_LETTERED = 0.035     # share of dark pixels above which a wooden square holds a letter
INK_EMPTY = 0.02         # ... and below which a square counts as empty / blank
BLANK_SATURATION = 0.65  # blank tile: saturation this far from empty-square towards tile level
LETTER_DARKNESS = 0.45   # letter pixels are darker than this fraction of the tile surface


@dataclass
class Occupancy:
    lettered: np.ndarray   # 15x15 bool: a tile with a printed letter
    blank: np.ndarray      # 15x15 bool: a blank tile (wood colour, no letter)


def _cell_features(cell: np.ndarray) -> dict:
    hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
    hue, sat, _ = (c.astype(np.float32) for c in cv2.split(hsv))
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY).astype(np.float32)
    surface = gray >= np.percentile(gray, 40)            # ignore ink when measuring colour
    return {
        "ink": float((gray < 0.5 * np.median(gray)).mean()),
        "premium": bool((sat > 170).mean() > 0.2),       # strongly coloured bonus square
        "hue": float(np.median(hue[surface])),
        "sat": float(np.median(sat)),
    }


def find_tiles(board: WarpedBoard) -> Occupancy:
    """Classify every square as lettered tile, blank tile or empty.

    Tiles are recognised by their wood colour combined with dark ink. Thresholds for
    blank tiles adapt to the photo: they sit between the saturation of the lettered
    tiles and that of the empty squares in the same image.
    """
    feats = [_cell_features(board.cell(r, c, inset=0.15))
             for r in range(GRID_SIZE) for c in range(GRID_SIZE)]
    ink = np.array([f["ink"] for f in feats])
    premium = np.array([f["premium"] for f in feats])
    hue = np.array([f["hue"] for f in feats])
    sat = np.array([f["sat"] for f in feats])

    woody = (hue >= 3) & (hue <= 32)
    lettered = (ink > INK_LETTERED) & woody
    empty = (ink < INK_EMPTY) & ~premium & ~lettered
    blank = np.zeros_like(lettered)
    if lettered.any() and empty.any():
        s_tile, s_empty = np.median(sat[lettered]), np.median(sat[empty])
        threshold = s_empty + BLANK_SATURATION * (s_tile - s_empty)
        blank = ~lettered & ~premium & woody & (ink < INK_EMPTY) & (sat > threshold)
    shape = (GRID_SIZE, GRID_SIZE)
    return Occupancy(lettered.reshape(shape), blank.reshape(shape))


def normalize_glyph(binary: np.ndarray, drop_border: bool = False) -> np.ndarray | None:
    """Keep the main letter blob of a binary image (ink = 255), centre it in a square
    and resize it to GLYPH_SIZE. Returns None when no plausible letter is found."""
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
    h, w = binary.shape
    best, best_score = None, -1.0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 0.01 * h * w:
            continue
        if drop_border and (x <= 0 or y <= 0 or x + bw >= w or y + bh >= h):
            continue  # gaps between neighbouring tiles touch the crop border
        cx, cy = centroids[i]
        distance = np.hypot((cx - 0.45 * w) / w, (cy - 0.45 * h) / h)
        score = area * (1.0 - distance)
        if bh < 0.25 * h:  # the small point value printed in the corner
            score *= 0.2
        if score > best_score:
            best, best_score = i, score
    if best is None:
        return None
    x, y, bw, bh, _ = stats[best]
    blob = (labels[y:y + bh, x:x + bw] == best).astype(np.uint8) * 255
    side = max(bw, bh)
    canvas = np.zeros((side, side), np.uint8)
    canvas[(side - bh) // 2:(side - bh) // 2 + bh, (side - bw) // 2:(side - bw) // 2 + bw] = blob
    canvas = cv2.copyMakeBorder(canvas, 2, 2, 2, 2, cv2.BORDER_CONSTANT)
    return cv2.resize(canvas, (GLYPH_SIZE, GLYPH_SIZE), interpolation=cv2.INTER_AREA)


def extract_glyph(cell: np.ndarray) -> np.ndarray | None:
    """Binary, normalised letter image from a (slightly enlarged) photo of one tile."""
    gray = cv2.GaussianBlur(cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    h, w = gray.shape
    surface = np.percentile(gray[h // 4:3 * h // 4, w // 4:3 * w // 4], 75)
    binary = (gray < LETTER_DARKNESS * surface).astype(np.uint8) * 255
    glyph = normalize_glyph(binary, drop_border=True)
    if glyph is None or (binary[h // 6:-h // 6, w // 6:-w // 6] > 0).mean() < 0.03:
        # Washed-out photo: the letter is not much darker than the tile. Fall back to Otsu.
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        fallback = normalize_glyph(binary, drop_border=True)
        if fallback is not None:
            glyph = fallback
    return glyph
