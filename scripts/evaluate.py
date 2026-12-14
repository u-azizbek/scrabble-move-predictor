"""Measure how well the pipeline reads real photos.

    python scripts/evaluate.py            # prints a Markdown report

Two measurements:
1. Letter classifier alone: 5-fold stratified cross-validation on the labelled tile crops
   in data/training (clean, pre-cropped letters).
2. Whole pipeline on photos: every photo listed in data/labels/manifest.csv is read from
   scratch (board detection -> tile detection -> letter classification) and compared with
   its hand-made label. Photos marked "tuning" were used to choose thresholds, so the
   headline number is computed on the "test" photos only.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scrabble_vision import BoardNotFoundError, read_board  # noqa: E402
from scrabble_vision.classifier import LetterClassifier, load_training_set  # noqa: E402


def compare(predicted: list[str], truth: list[str]) -> dict:
    s = dict(tiles=0, found=0, false_tiles=0, letters=0, correct=0, blanks=0, blanks_found=0)
    for prow, trow in zip(predicted, truth):
        for p, t in zip(prow, trow):
            if t == ".":
                s["false_tiles"] += p != "."
                continue
            s["tiles"] += 1
            s["found"] += p != "."
            if t == "?":
                s["blanks"] += 1
                s["blanks_found"] += p == "?"
            else:
                s["letters"] += 1
                s["correct"] += p == t
    return s


def main() -> int:
    features, labels = load_training_set()
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    cv_acc = cross_val_score(LetterClassifier().model, features, labels, cv=cv)
    print("## Letter classifier (cross-validation on data/training)\n")
    print(f"{len(labels)} letter crops, 26 classes: accuracy {cv_acc.mean():.1%} ± {cv_acc.std():.1%}\n")

    print("## Full pipeline on photos\n")
    print("| photo | split | tiles found | false tiles | letters correct | blank found |")
    print("|---|---|---|---|---|---|")
    totals = {"tuning": [], "test": []}
    with open(ROOT / "data" / "labels" / "manifest.csv") as fh:
        for row in csv.DictReader(fh):
            truth = (ROOT / "data" / "labels" / row["label"]).read_text().split()
            name = Path(row["image"]).name
            try:
                reading = read_board(ROOT / row["image"])
            except BoardNotFoundError:
                print(f"| {name} | {row['split']} | board not found | | | |")
                totals[row["split"]].append(compare(["." * 15] * 15, truth))
                continue
            s = compare(reading.rows, truth)
            totals[row["split"]].append(s)
            print(f"| {name} | {row['split']} | {s['found']}/{s['tiles']} | {s['false_tiles']} | "
                  f"{s['correct']}/{s['letters']} ({s['correct'] / s['letters']:.1%}) | "
                  f"{s['blanks_found']}/{s['blanks']} |")

    print()
    for split, rows in totals.items():
        if not rows:
            continue
        agg = {k: sum(r[k] for r in rows) for k in rows[0]}
        per_photo = np.array([r["correct"] / r["letters"] for r in rows])
        print(f"**{split}** ({len(rows)} photos): letters {agg['correct']}/{agg['letters']} = "
              f"{agg['correct'] / agg['letters']:.1%} correct (median photo {np.median(per_photo):.1%}), "
              f"tiles found {agg['found']}/{agg['tiles']}, false tiles {agg['false_tiles']}, "
              f"blanks found {agg['blanks_found']}/{agg['blanks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
