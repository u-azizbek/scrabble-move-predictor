import cv2
import numpy as np
import pytest

from conftest import ROOT
from scrabble_vision import BoardNotFoundError, read_board, score_photos
from scrabble_vision.cli import main

SAMPLE = ROOT / "notebooks" / "assets" / "sample.jpg"
RAW = ROOT / "data" / "raw"


def test_reads_sample_photo_exactly():
    truth = (ROOT / "data" / "labels" / "sample.txt").read_text().split()
    assert read_board(SAMPLE).rows == truth


def test_board_is_detected_in_standard_orientation():
    reading = read_board(SAMPLE)
    # The play area is square and the 15 cells fill most of it.
    grid = reading.board.grid
    assert abs(grid.pitch_x - grid.pitch_y) < 2
    assert 14 * grid.pitch_x < reading.board.image.shape[1]


def test_photo_without_board_raises():
    with pytest.raises(BoardNotFoundError):
        read_board(np.full((400, 400, 3), 200, np.uint8))


@pytest.mark.parametrize("before, after, word, points", [
    ("img_21.jpg", "img_4.jpg", "BENDS", 22),     # opening move on the centre star
    ("img_4.jpg", "img_25.jpg", "WIDER", 11),
])
def test_scores_real_moves(before, after, word, points):
    move, _, _ = score_photos(RAW / before, RAW / after)
    assert move.valid
    assert move.main_word.text == word
    assert move.score == points


def test_cli_read_and_annotate(tmp_path, capsys):
    out = tmp_path / "annotated.jpg"
    assert main(["read", str(SAMPLE), "--out", str(out)]) == 0
    assert "W I P E" in capsys.readouterr().out
    assert cv2.imread(str(out)) is not None


def test_cli_missing_file(capsys):
    assert main(["read", "does-not-exist.jpg"]) == 3
