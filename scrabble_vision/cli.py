"""Command line interface.

    scrabble-vision read  board.jpg [--out annotated.jpg] [--json]
    scrabble-vision score before.jpg after.jpg [--out annotated.jpg] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys

import cv2

from .board_detector import BoardNotFoundError
from .pipeline import annotate, read_board, score_photos
from .scoring import InvalidMove


def _reading_dict(reading) -> dict:
    return {
        "rows": reading.rows,
        "tiles": reading.tile_count,
        "uncertain": [{"row": r, "col": c, "letter": ch, "confidence": round(p, 3)}
                      for r, c, ch, p in reading.uncertain_cells()],
    }


def _move_dict(move) -> dict:
    return {
        "score": move.score,
        "valid": move.valid,
        "bingo": move.bingo,
        "tiles": [{"row": r, "col": c, "letter": ch} for r, c, ch in move.tiles],
        "words": [{"word": w.text, "row": w.start[0], "col": w.start[1],
                   "direction": "across" if w.horizontal else "down",
                   "score": w.score, "valid": w.valid} for w in move.words],
    }


def cmd_read(args) -> int:
    reading = read_board(args.image)
    if args.json:
        print(json.dumps(_reading_dict(reading), indent=2))
    else:
        print(reading)
        print(f"\n{reading.tile_count} tiles", end="")
        uncertain = reading.uncertain_cells()
        print(f", {len(uncertain)} low-confidence reads" if uncertain else "")
    if args.out:
        cv2.imwrite(args.out, annotate(reading))
    return 0


def cmd_score(args) -> int:
    try:
        move, _, after = score_photos(args.before, args.after)
    except InvalidMove as exc:
        print(f"Not a valid move: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(_move_dict(move), indent=2))
    else:
        for w in move.words:
            flag = "" if w.valid else "   <- not in the dictionary"
            print(f"{w.text.upper():<15} {'across' if w.horizontal else 'down':<6} {w.score:>3}{flag}")
        if move.bingo:
            print(f"{'bingo bonus':<22} 50")
        print(f"{'total':<22} {move.score:>3}")
    if args.out:
        cv2.imwrite(args.out, annotate(after, move))
    return 0 if move.valid else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="scrabble-vision", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("read", help="print the letters on the board in a photo")
    p.add_argument("image")
    p.add_argument("--out", help="write an annotated top-down image here")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_read)

    p = sub.add_parser("score", help="score the move made between two photos")
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--out", help="write an annotated top-down image of the second photo here")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (BoardNotFoundError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
