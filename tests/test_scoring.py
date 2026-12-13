import importlib.util

import pytest

from conftest import ROOT
from scrabble_vision.scoring import (LETTER_MULTIPLIER, PREMIUM_LAYOUT, WORD_MULTIPLIER, InvalidMove,
                                     score_move)

EMPTY = ["." * 15] * 15


def board(*placements):
    """Build a board from (row, col, word, across?) placements."""
    rows = [list(r) for r in EMPTY]
    for r, c, word, across in placements:
        for i, ch in enumerate(word):
            rows[r + (0 if across else i)][c + (i if across else 0)] = ch
    return ["".join(r) for r in rows]


def test_premium_layout_matches_original_tables():
    spec = importlib.util.spec_from_file_location("legacy_scoring", ROOT / "src" / "scoring.py")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    for r in range(15):
        for c in range(15):
            sq = PREMIUM_LAYOUT[r][c]
            assert LETTER_MULTIPLIER.get(sq, 1) == legacy.get_letter_mult(c, r)
            assert WORD_MULTIPLIER.get(sq, 1) == legacy.get_word_mult(c, r)


def test_first_move_uses_centre_double_word():
    move = score_move(EMPTY, board((7, 3, "BENDS", True)))
    # B on a double-letter square: (3*2 + 1 + 1 + 2 + 1) * 2 for the centre star
    assert move.valid and move.score == 22
    assert move.main_word.text == "BENDS"


def test_first_move_must_cover_centre():
    with pytest.raises(InvalidMove, match="centre"):
        score_move(EMPTY, board((0, 0, "CAT", True)))


def test_extending_a_word_scores_only_new_premiums():
    before = board((7, 3, "BENDS", True))
    after = board((7, 3, "BENDS", True), (5, 6, "WIDER", False))
    move = score_move(before, after)
    # W I (DL) D E (DL) R  ->  4 + 1*2 + 2 + 1*2 + 1
    assert [w.text for w in move.words] == ["WIDER"]
    assert move.score == 11


def test_cross_words_are_scored():
    before = board((7, 5, "AT", True))
    after = board((7, 5, "AT", True), (8, 5, "NO", True))
    move = score_move(before, after)
    assert sorted(w.text for w in move.words) == ["AN", "NO", "TO"]
    assert move.valid


def test_unknown_blank_is_resolved_with_the_dictionary():
    before = board((9, 11, "TOP", True))
    after = board((5, 14, "ZERO?", False), (9, 11, "TOP", True))
    move = score_move(before, after)
    assert {w.text for w in move.words} == {"ZEROs", "TOPs"}
    # Z E R(triple word) O + blank: (10+1+1+1+0)*3, TOPS: 1+1+3+0
    assert move.score == 39 + 5
    assert move.valid


def test_premiums_count_only_when_covered_by_a_new_tile():
    before = board((5, 14, "ZERO", False), (9, 11, "TOP", True))
    after = board((5, 14, "ZERO?", False), (9, 11, "TOP", True))
    # Only the blank is new, so the triple word under the R no longer applies: 13 + 5
    assert score_move(before, after).score == 18


def test_bingo_bonus():
    move = score_move(EMPTY, board((7, 1, "QUARTZY", True)))
    assert move.bingo and move.score == move.words[0].score + 50


def test_invalid_word_is_flagged_not_rejected():
    move = score_move(EMPTY, board((7, 6, "XQZ", True)))
    assert not move.valid


@pytest.mark.parametrize("after, message", [
    (board((7, 3, "BENDS", True), (0, 0, "AT", True)), "touch"),
    (board((7, 3, "BENDS", True), (5, 3, "A", True), (5, 5, "A", True)), "gap"),
    (board((7, 3, "BENDS", True), (5, 0, "A", True), (6, 1, "A", True)), "single row"),
    (EMPTY, "removed"),
])
def test_illegal_moves(after, message):
    with pytest.raises(InvalidMove, match=message):
        score_move(board((7, 3, "BENDS", True)), after)


def test_no_new_tiles():
    b = board((7, 3, "BENDS", True))
    with pytest.raises(InvalidMove, match="no new tiles"):
        score_move(b, b)
