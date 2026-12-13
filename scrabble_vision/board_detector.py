"""Locate the 15x15 playing grid in a photo and warp it to a square, top-down view.

Pipeline
1. The red frame of the board is the largest saturated-red region in the photo.
2. Inside that frame, the light play area is closed morphologically and fitted with a
   quadrilateral.
3. The red "SCRABBLE" side panel is the widest red margin around the play area, so the
   corner order is rotated until it sits on the left. Every photo of a game therefore
   comes out in the same orientation, which is needed to compare two photos.
4. After warping, the grid lines (bright, thin and straight) are found with a top-hat
   filter, and 16 equally spaced lines are fitted along each axis. This corrects the
   small errors in the quadrilateral.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

GRID_SIZE = 15


class BoardNotFoundError(RuntimeError):
    """Raised when no board with a red frame can be found in the photo."""


@dataclass
class Grid:
    """Position of the 15x15 grid inside the warped image, in pixels."""

    x0: float
    pitch_x: float
    y0: float
    pitch_y: float

    def cell_box(self, row: int, col: int, inset: float = 0.0) -> tuple[int, int, int, int]:
        """(x_start, y_start, x_end, y_end) of a cell. A negative inset grows the box."""
        dx, dy = inset * self.pitch_x, inset * self.pitch_y
        xa = self.x0 + col * self.pitch_x + dx
        ya = self.y0 + row * self.pitch_y + dy
        xb = self.x0 + (col + 1) * self.pitch_x - dx
        yb = self.y0 + (row + 1) * self.pitch_y - dy
        return int(round(xa)), int(round(ya)), int(round(xb)), int(round(yb))

    def cell_center(self, row: int, col: int) -> tuple[int, int]:
        return (int(round(self.x0 + (col + 0.5) * self.pitch_x)),
                int(round(self.y0 + (row + 0.5) * self.pitch_y)))


@dataclass
class WarpedBoard:
    image: np.ndarray          # square, top-down BGR image of the play area
    grid: Grid                 # where the 15x15 cells are inside `image`
    corners: np.ndarray        # play-area corners in the original photo (TL, TR, BR, BL)

    def cell(self, row: int, col: int, inset: float = 0.0) -> np.ndarray:
        h, w = self.image.shape[:2]
        xa, ya, xb, yb = self.grid.cell_box(row, col, inset)
        return self.image[max(ya, 0):min(yb, h), max(xa, 0):min(xb, w)]


# --------------------------------------------------------------------------- helpers

def _red_mask(hsv: np.ndarray) -> np.ndarray:
    h, s, v = cv2.split(hsv)
    return ((h < 10) | (h > 165)) & (s > 110) & (v > 60)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
                    np.float32)


def _quad_from_contour(contour: np.ndarray) -> np.ndarray:
    perimeter = cv2.arcLength(contour, True)
    for eps in np.linspace(0.01, 0.08, 15):
        approx = cv2.approxPolyDP(contour, eps * perimeter, True)
        if len(approx) == 4:
            return order_corners(approx)
    return order_corners(cv2.boxPoints(cv2.minAreaRect(contour)))


# --------------------------------------------------------------------------- detection

def find_play_area(image: np.ndarray, max_side: int = 1000) -> np.ndarray:
    """Return the four corners (TL, TR, BR, BL) of the light play area in `image`."""
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    small = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)

    red = _red_mask(hsv).astype(np.uint8) * 255
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise BoardNotFoundError("no red board frame found in the photo")
    frame = max(contours, key=cv2.contourArea)
    if cv2.contourArea(frame) < 0.02 * small.shape[0] * small.shape[1]:
        raise BoardNotFoundError("the red region is too small to be a board frame")

    board_mask = np.zeros_like(red)
    cv2.drawContours(board_mask, [cv2.convexHull(frame)], -1, 255, -1)
    light = ((v > 90) & (s < 120)).astype(np.uint8) * 255
    inner = cv2.bitwise_and(cv2.bitwise_and(light, board_mask), cv2.bitwise_not(red))
    k = max(3, int(0.01 * max_side)) | 1
    inner = cv2.morphologyEx(inner, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8), iterations=2)
    inner = cv2.morphologyEx(inner, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    contours, _ = cv2.findContours(inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise BoardNotFoundError("no light play area found inside the board frame")
    play = cv2.convexHull(max(contours, key=cv2.contourArea))
    return _quad_from_contour(play) / scale


def orient_corners(image: np.ndarray, corners: np.ndarray, out: int = 600) -> np.ndarray:
    """Rotate the corner order so the wide red side panel ends up on the left."""
    centre = corners.mean(0)
    grow = 1.45
    big = centre + (corners - centre) * grow
    m = cv2.getPerspectiveTransform(big.astype(np.float32),
                                    np.float32([[0, 0], [out, 0], [out, out], [0, out]]))
    hsv = cv2.cvtColor(cv2.warpPerspective(image, m, (out, out)), cv2.COLOR_BGR2HSV)
    red = _red_mask(hsv)
    band = int(out * (1 - 1 / grow) / 2)
    sides = [red[:, :band].mean(), red[:band, :].mean(), red[:, -band:].mean(), red[-band:, :].mean()]
    k = int(np.argmax(sides))  # quarter turns between the panel and the left side
    return np.roll(corners, -k, axis=0) if k else corners


def _fit_lines(profile: np.ndarray, margin: float, n_cells: int = GRID_SIZE) -> tuple[float, float]:
    """Offset and pitch of n_cells+1 equally spaced peaks, searched near the expected grid."""
    length = len(profile)
    expected_pitch = (1 - 2 * margin) * length / n_cells
    smooth = np.convolve(profile, np.ones(3) / 3, mode="same")
    best_score, best = -1.0, (margin * length, expected_pitch)
    for pitch in np.arange(0.95 * expected_pitch, 1.05 * expected_pitch, 0.25):
        start = length / 2 - pitch * n_cells / 2
        for offset in np.arange(start - 0.4 * pitch, start + 0.4 * pitch, 0.5):
            idx = np.round(offset + pitch * np.arange(n_cells + 1)).astype(int)
            idx = idx[(idx >= 0) & (idx < length)]
            if len(idx) < n_cells:
                continue
            score = smooth[idx].mean()
            if score > best_score:
                best_score, best = score, (offset, pitch)
    return float(best[0]), float(best[1])


def fit_grid(warped: np.ndarray, margin: float) -> Grid:
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    size = warped.shape[0]
    k = max(3, size // 120) | 1
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    vertical = cv2.morphologyEx(tophat, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (1, size // 30)))
    horizontal = cv2.morphologyEx(tophat, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (size // 30, 1)))
    x0, px = _fit_lines(vertical.mean(0), margin)
    y0, py = _fit_lines(horizontal.mean(1), margin)
    return Grid(x0, px, y0, py)


def detect_board(image: np.ndarray, size: int = 900, margin: float = 0.04) -> WarpedBoard:
    """Find the board in a BGR photo and return a square top-down view with its grid."""
    if image is None or image.ndim != 3:
        raise ValueError("expected a BGR colour image")
    corners = orient_corners(image, find_play_area(image))
    m = margin * size
    target = np.float32([[m, m], [size - m, m], [size - m, size - m], [m, size - m]])
    warped = cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, target), (size, size))
    return WarpedBoard(warped, fit_grid(warped, margin), corners)
