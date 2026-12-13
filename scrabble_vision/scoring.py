"""Scrabble rules: find the move between two board states, check it and score it.

Boards are 15 strings of 15 characters:
  '.'        empty square
  'A'..'Z'   tile with a printed letter
  'a'..'z'   blank tile standing for that letter (worth 0 points)
  '?'        blank tile whose letter is not known yet
"""
from __future__ import annotations

import itertools
import string
from dataclasses import dataclass, field

from . import twl

SIZE = 15
CENTER = (7, 7)
BINGO_BONUS = 50
EMPTY, UNKNOWN_BLANK = ".", "?"

LETTER_POINTS = {
    **dict.fromkeys("AEIOULNSTR", 1), **dict.fromkeys("DG", 2), **dict.fromkeys("BCMP", 3),
    **dict.fromkeys("FHVWY", 4), "K": 5, **dict.fromkeys("JX", 8), **dict.fromkeys("QZ", 10),
}

# T = triple word, D = double word (the centre star is one), t = triple letter, d = double letter
PREMIUM_LAYOUT = (
    "T..d...T...d..T",
    ".D...t...t...D.",
    "..D...d.d...D..",
    "d..D...d...D..d",
    "....D.....D....",
    ".t...t...t...t.",
    "..d...d.d...d..",
    "T..d...D...d..T",
    "..d...d.d...d..",
    ".t...t...t...t.",
    "....D.....D....",
    "d..D...d...D..d",
    "..D...d.d...D..",
    ".D...t...t...D.",
    "T..d...T...d..T",
)
LETTER_MULTIPLIER = {"d": 2, "t": 3}
WORD_MULTIPLIER = {"D": 2, "T": 3}


class InvalidMove(ValueError):
    """The difference between the two boards is not a legal single move."""


@dataclass
class Word:
    text: str                       # as on the board, blanks in lower case
    start: tuple[int, int]          # (row, col) of the first letter
    horizontal: bool
    score: int
    valid: bool


@dataclass
class Move:
    tiles: list[tuple[int, int, str]]       # newly placed (row, col, letter)
    words: list[Word] = field(default_factory=list)
    bingo: bool = False

    @property
    def score(self) -> int:
        return sum(w.score for w in self.words) + (BINGO_BONUS if self.bingo else 0)

    @property
    def valid(self) -> bool:
        return all(w.valid for w in self.words)

    @property
    def main_word(self) -> Word:
        return max(self.words, key=lambda w: len(w.text))


def normalize_board(rows) -> list[str]:
    rows = [r.strip() for r in (rows.strip().splitlines() if isinstance(rows, str) else rows)]
    if len(rows) != SIZE or any(len(r) != SIZE for r in rows):
        raise ValueError("a board must have 15 rows of 15 characters")
    allowed = set(string.ascii_letters) | {EMPTY, UNKNOWN_BLANK}
    bad = {ch for r in rows for ch in r} - allowed
    if bad:
        raise ValueError(f"unexpected characters on the board: {''.join(sorted(bad))}")
    return rows


def letter_score(ch: str) -> int:
    return LETTER_POINTS[ch] if ch.isupper() else 0  # blanks (lower case or '?') score 0


def is_word(text: str) -> bool:
    return len(text) >= 2 and twl.check(text.lower())


def _word_through(board: list[str], row: int, col: int, horizontal: bool) -> list[tuple[int, int]]:
    dr, dc = (0, 1) if horizontal else (1, 0)
    r, c = row, col
    while 0 <= r - dr and 0 <= c - dc and board[r - dr][c - dc] != EMPTY:
        r, c = r - dr, c - dc
    cells = []
    while r < SIZE and c < SIZE and board[r][c] != EMPTY:
        cells.append((r, c))
        r, c = r + dr, c + dc
    return cells


def _score_word(board: list[str], cells: list[tuple[int, int]], new: set[tuple[int, int]]) -> int:
    total, word_mult = 0, 1
    for r, c in cells:
        points = letter_score(board[r][c])
        if (r, c) in new:
            square = PREMIUM_LAYOUT[r][c]
            points *= LETTER_MULTIPLIER.get(square, 1)
            word_mult *= WORD_MULTIPLIER.get(square, 1)
        total += points
    return total * word_mult


def placed_tiles(before: list[str], after: list[str]) -> list[tuple[int, int, str]]:
    placed = []
    for r in range(SIZE):
        for c in range(SIZE):
            b, a = before[r][c], after[r][c]
            if b == EMPTY and a != EMPTY:
                placed.append((r, c, a))
            elif b != EMPTY and a == EMPTY:
                raise InvalidMove(f"tile at row {r}, column {c} was removed")
            elif b != a and b.upper() != a.upper() and UNKNOWN_BLANK not in (a, b):
                raise InvalidMove(f"tile at row {r}, column {c} changed from {b} to {a}")
    return placed


def _formed_words(board: list[str], new: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    rows = {r for r, _ in new}
    cols = {c for _, c in new}
    if len(rows) > 1 and len(cols) > 1:
        raise InvalidMove("new tiles are not in a single row or column")
    if len(new) == 1:
        r, c = new[0]
        lines = [_word_through(board, r, c, True), _word_through(board, r, c, False)]
        words = [w for w in lines if len(w) > 1]
        if not words:
            raise InvalidMove("a single tile must form a word with tiles already on the board")
        return words
    horizontal = len(rows) == 1
    main = _word_through(board, *new[0], horizontal)
    if not set(new) <= set(main):
        raise InvalidMove("new tiles are not connected in one line (there is a gap)")
    words = [main]
    for r, c in new:
        cross = _word_through(board, r, c, not horizontal)
        if len(cross) > 1:
            words.append(cross)
    return words


def score_move(before, after, resolve_blanks: bool = True) -> Move:
    """Find, check and score the move that turns `before` into `after`.

    Unknown blanks ('?') inside the words of the move are assigned the letters that make
    every word valid, choosing the highest-scoring assignment when several work.
    """
    before, after = normalize_board(before), normalize_board(after)
    tiles = placed_tiles(before, after)
    if not tiles:
        raise InvalidMove("no new tiles were placed")
    new = [(r, c) for r, c, _ in tiles]
    first_move = all(ch == EMPTY for row in before for ch in row)
    if first_move and CENTER not in new:
        raise InvalidMove("the first move must cover the centre square")
    word_cells = _formed_words(after, new)
    if not first_move and all(set(w) <= set(new) for w in word_cells):
        raise InvalidMove("the move does not touch any tile already on the board")

    unknown = sorted({cell for w in word_cells for cell in w if after[cell[0]][cell[1]] == UNKNOWN_BLANK})
    if len(unknown) > 2:
        resolve_blanks = False  # 26^3+ assignments: report the words unresolved instead
    options = itertools.product(string.ascii_lowercase, repeat=len(unknown)) if resolve_blanks and unknown else [()]

    best: Move | None = None
    for letters in options:
        board = [list(r) for r in after]
        for (r, c), ch in zip(unknown, letters):
            board[r][c] = ch
        board = ["".join(r) for r in board]
        new_set = set(new)
        words = [Word(text="".join(board[r][c] for r, c in cells), start=cells[0],
                      horizontal=len(cells) > 1 and cells[0][0] == cells[1][0],
                      score=_score_word(board, cells, new_set), valid=False)
                 for cells in word_cells]
        for w in words:
            w.valid = UNKNOWN_BLANK not in w.text and is_word(w.text)
        move = Move(tiles=[(r, c, board[r][c]) for r, c in new], words=words, bingo=len(new) == 7)
        if best is None or (move.valid, move.score) > (best.valid, best.score):
            best = move
    return best
