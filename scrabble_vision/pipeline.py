"""End-to-end: photo -> 15x15 letter grid -> scored move."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .board_detector import GRID_SIZE, WarpedBoard, detect_board
from .classifier import LetterClassifier, default_classifier
from .scoring import EMPTY, UNKNOWN_BLANK, Move, score_move
from .tiles import extract_glyph, find_tiles

LOW_CONFIDENCE = 0.5


@dataclass
class BoardReading:
    rows: list[str]               # 15 strings: '.', 'A'..'Z' or '?' (blank tile)
    confidence: np.ndarray        # 15x15 classifier probability (1.0 for empty/blank)
    board: WarpedBoard

    def __str__(self) -> str:
        return "\n".join(" ".join(row) for row in self.rows)

    @property
    def tile_count(self) -> int:
        return sum(ch != EMPTY for row in self.rows for ch in row)

    def uncertain_cells(self, threshold: float = LOW_CONFIDENCE) -> list[tuple[int, int, str, float]]:
        return [(r, c, self.rows[r][c], float(self.confidence[r, c]))
                for r in range(GRID_SIZE) for c in range(GRID_SIZE)
                if self.rows[r][c] not in (EMPTY, UNKNOWN_BLANK) and self.confidence[r, c] < threshold]


def load_image(source) -> np.ndarray:
    if isinstance(source, np.ndarray):
        return source
    image = cv2.imread(str(Path(source)))
    if image is None:
        raise FileNotFoundError(f"could not read image: {source}")
    return image


def read_board(source, classifier: LetterClassifier | None = None) -> BoardReading:
    """Read every tile on the board in a photo (path or BGR array)."""
    board = detect_board(load_image(source))
    occupancy = find_tiles(board)
    classifier = classifier or default_classifier()

    grid = [[EMPTY] * GRID_SIZE for _ in range(GRID_SIZE)]
    confidence = np.ones((GRID_SIZE, GRID_SIZE), np.float32)
    cells, glyphs = [], []
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if occupancy.blank[r, c]:
                grid[r][c] = UNKNOWN_BLANK
            elif occupancy.lettered[r, c]:
                glyph = extract_glyph(board.cell(r, c, inset=-0.08))
                if glyph is None:
                    grid[r][c], confidence[r, c] = UNKNOWN_BLANK, 0.0
                else:
                    cells.append((r, c))
                    glyphs.append(glyph)
    for (r, c), (letter, p) in zip(cells, classifier.predict(glyphs)):
        grid[r][c], confidence[r, c] = letter.upper(), p
    return BoardReading(["".join(row) for row in grid], confidence, board)


def score_photos(before, after, classifier: LetterClassifier | None = None) -> tuple[Move, BoardReading, BoardReading]:
    """Read two photos of the same game and score the move made between them.

    Squares already occupied in `before` keep their earlier reading, so a letter that is
    misread in only one of the two photos cannot appear as a change.
    """
    first = read_board(before, classifier)
    second = read_board(after, classifier)
    merged = []
    for old, new in zip(first.rows, second.rows):
        merged.append("".join(o if o != EMPTY and n != EMPTY else n for o, n in zip(old, new)))
    return score_move(first.rows, merged), first, second


def annotate(reading: BoardReading, move: Move | None = None) -> np.ndarray:
    """Top-down board image with the recognised letters drawn on each tile.

    Green: placed in `move` (a blank shows the lower-case letter it was resolved to);
    blue: already on the board; orange: low-confidence read.
    """
    image = reading.board.image.copy()
    grid = reading.board.grid
    placed = {(r, c): ch for r, c, ch in move.tiles} if move else {}
    new = set(placed)
    font_scale = grid.pitch_x / 40
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            ch = placed.get((r, c), reading.rows[r][c])  # resolved blanks show as lower case
            if ch == EMPTY:
                continue
            xa, ya, xb, yb = grid.cell_box(r, c, inset=0.06)
            if (r, c) in new:
                color = (60, 180, 60)
            elif reading.confidence[r, c] < LOW_CONFIDENCE:
                color = (0, 140, 255)
            else:
                color = (200, 120, 40)
            cv2.rectangle(image, (xa, ya), (xb, yb), color, 2)
            cv2.putText(image, ch, (xa + 3, yb - 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2,
                        cv2.LINE_AA)
    if move:
        label = f"{move.main_word.text.upper()}  {move.score} pts" + ("" if move.valid else "  (invalid)")
        cv2.rectangle(image, (0, 0), (image.shape[1], int(grid.pitch_y * 0.9)), (255, 255, 255), -1)
        cv2.putText(image, label, (10, int(grid.pitch_y * 0.65)), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale * 1.2, (30, 30, 30), 2, cv2.LINE_AA)
    return image
