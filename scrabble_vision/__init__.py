"""Read a Scrabble board from a photo and score the move between two photos."""
from .board_detector import BoardNotFoundError, detect_board
from .pipeline import BoardReading, annotate, read_board, score_photos
from .scoring import InvalidMove, Move, score_move

__all__ = [
    "BoardNotFoundError", "BoardReading", "InvalidMove", "Move",
    "annotate", "detect_board", "read_board", "score_move", "score_photos",
]
__version__ = "2.0.0"
