# Scrabble Move Predictor

![CI](https://github.com/u-azizbek/scrabble-move-predictor/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

Reads a Scrabble board from an ordinary phone photo, recognises every tile, and **scores the move played between two photos**: words formed, premium squares, blanks, bingo bonus and dictionary check.

<img src="docs/demo_move.jpg" alt="Photo of a board and the recognised board with the move ZEROS scored at 44 points" width="100%" />

<sub>Left: input photo. Right: the board found, straightened and read. Green tiles are the move (Z E R O + a blank resolved to S); the score is ZEROS 39 (triple word) + TOPS 5 = 44.</sub>

```console
$ scrabble-vision score data/raw/img_34.jpg data/raw/img_19.jpg
ZEROs           down    39
TOPs            across   5
total                   44
```

## Results

Measured with [`scripts/evaluate.py`](scripts/evaluate.py) on hand-labelled photos. CI runs the same script and publishes the report on every push.

| | Accuracy |
|---|---|
| Letter classifier alone, 5-fold CV on 1,088 labelled letter crops | **98.6%** |
| Full pipeline on 11 held-out photos (1,078 letters) | **90.9%** of letters correct |
| … median photo | **99.0%** |
| Tiles found / false tiles on those photos | 1,070 of 1,089 / 5 |
| Blank tiles found | 10 of 11 |
| v1 pipeline (course submission, KNN), from the [project report](Report/) | ≈ 72% |

Nine of the eleven test photos are read at 95.9–100%. The two weak ones explain most of the errors: in one the board's right edge is cut off and the image is soft (74.5%), and one shows a different board edition with smaller letters (36.7%).

**How independent is this test?** Thresholds were tuned on two photos (`sample.jpg`, `img_8.jpg`), which are excluded from the test numbers. The letter crops used for training come from the same upstream project as the photos (see [Credits](#credits)), so some of them may have been cut from these photos. The pipeline number therefore shows how well detection and classification work together on this board, not how well the classifier generalises to new tile designs.

## How it works

```
photo ─► find red frame ─► fit play area ─► rotate so the side panel is left ─► warp to a square
                                                                                    │
score ◄─ rules engine ◄─ letter SVM (HOG) ◄─ letter crop ◄─ tile / blank / empty ◄─ fit 15×15 grid lines
```

1. **Board detection** ([`board_detector.py`](scrabble_vision/board_detector.py)): the largest saturated-red region is the board frame, and the light play area inside it is fitted with a quadrilateral. The wide red "SCRABBLE" panel is used to fix the rotation, so every photo of a game comes out the same way round. No markers are needed.
2. **Grid fitting**: after the perspective warp, the thin bright grid lines are found with a morphological top-hat filter, and 16 equally spaced lines are fitted on each axis. This corrects small errors in the quadrilateral.
3. **Tile detection** ([`tiles.py`](scrabble_vision/tiles.py)): a square holds a tile when it has wood colour and dark ink. A **blank** has wood colour without ink; its saturation threshold adapts to each photo's lighting.
4. **Letter crops**: letter pixels are separated relative to the tile's own brightness. Blobs touching the crop edge (gaps between tiles) and the small point digit are discarded. The letter is centred and scaled to 24×24 px.
5. **Classifier** ([`classifier.py`](scrabble_vision/classifier.py)): HOG plus low-resolution pixel features with an RBF SVM. It trains from `data/training/` in about a second on first use, so no binary model is stored.
6. **Rules engine** ([`scoring.py`](scrabble_vision/scoring.py)) checks and scores the move:
   - it finds the new tiles and checks they lie in one line with no gaps;
   - the move must touch existing tiles, or cover the centre square on the first move;
   - it collects the main word and every cross-word;
   - letter and word premiums count only under new tiles, and seven tiles earn the 50-point bingo;
   - words are checked against the TWL06 dictionary;
   - unknown blanks get the letters that make all words valid, choosing the highest score.
7. **Two-photo scoring** ([`pipeline.py`](scrabble_vision/pipeline.py)): squares that were already filled keep their earlier reading. A letter misread in only one photo therefore cannot show up as a fake change.

## Quick start

```bash
git clone https://github.com/u-azizbek/scrabble-move-predictor.git
cd scrabble-move-predictor
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

```bash
scrabble-vision read  data/raw/img_24.jpg --out board.jpg       # print the 15×15 grid, save an annotated image
scrabble-vision score data/raw/img_21.jpg data/raw/img_4.jpg     # opening move: BENDS, 22 points
scrabble-vision score data/raw/img_4.jpg data/raw/img_25.jpg --json
pytest -q                                                        # 21 tests: rules, real photos, CLI
python scripts/evaluate.py                                       # accuracy report (Markdown)
```

From Python:

```python
from scrabble_vision import read_board, score_photos, score_move

reading = read_board("photo.jpg")
print(reading)                        # 15 rows, '.' empty, '?' blank
print(reading.uncertain_cells())      # reads with a small classifier margin

move, before, after = score_photos("before.jpg", "after.jpg")
print(move.score, [(w.text, w.score, w.valid) for w in move.words])
```

## Limitations

- Tuned for the standard red-framed board in this dataset. Eleven of the 55 photos show a vintage board without a red frame: these raise `BoardNotFoundError`. A few photos of other editions are detected but read poorly.
- Blurred photos and other tile fonts reduce accuracy (see the two weak test photos above).
- Two photos only make sense to compare when exactly one move separates them; otherwise the engine reports why the change is not a legal single move.

## Project structure

```
scrabble_vision/        v2 pipeline (package + CLI)
  board_detector.py     red frame → play area → orientation → warp → grid fit
  tiles.py              tile / blank / empty decision, letter crops
  classifier.py         HOG + SVM letter classifier
  scoring.py            rules engine: move detection, validation, scoring, blanks
  pipeline.py           read_board, score_photos, annotate
  cli.py                `scrabble-vision read | score`
  twl.py                TWL06 tournament dictionary (compressed DAWG)
scripts/evaluate.py     accuracy report on labelled photos
tests/                  unit tests for the rules, end-to-end tests on real photos
data/raw/               55 board photos
data/training/          labelled letter crops (a–z, plus star)
data/labels/            hand-made ground truth for the evaluation photos
src/, notebooks/        v1: the original course pipeline and exploration notebooks
Report/                 course report (PDF + LaTeX)
```

## Project history

**v1 (course project).** A two-person project for the Applied AI Lab at **Universität Passau**. It covers ArUco/contour corner detection, a KNN letter classifier, Z-score blank detection, and exploration notebooks comparing Tesseract OCR, Hough lines and segmentation. Results are in [`Report/`](Report/) and [`notebooks/main.ipynb`](notebooks/main.ipynb).

| Member | Contribution |
|---|---|
| **Azizbek Urmonov** | KNN letter classifier, scoring logic, end-to-end pipeline integration |
| Haci Mustafa Demir | Data collection, preprocessing, board segmentation |

**v2 (this version).** Azizbek's rewrite of the vision pipeline after the course:
- marker-free board detection with orientation correction and grid-line fitting;
- colour plus ink tile detection, and an SVM classifier on HOG features;
- a rules engine written from scratch, with blank resolution;
- a CLI, tests, CI and a reproducible evaluation on labelled photos.

Letter accuracy on real photos rose from about 72% to 90.9%.

## Credits

This project builds on [jheidel/scrabble-opencv](https://github.com/jheidel/scrabble-opencv) by Jeff Heidel (MIT License):
- the 55 board photos;
- the labelled letter crops;
- the TWL06 dictionary module;
- the v1 modules in `src/`.

[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) lists exactly what came from where and includes the license.
