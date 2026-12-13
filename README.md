# Scrabble Move Predictor

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

A computer-vision pipeline that reads a Scrabble board from a single photo, recognises every tile and **scores the move automatically**, with no manual input.

Built as a two-person project for the Applied AI Lab at **Universität Passau**. The full write-up is in [`Report/Final_report{Scrabble}.pdf`](Report/).

| Input photo | Rectified board |
|:---:|:---:|
| <img src="notebooks/assets/sample.jpg" width="380" /> | <img src="notebooks/assets/output_images/transformed_scrabble_board.jpg" width="320" /> |

---

## Highlights

- **No OCR.** Letters are recognised by a K-Nearest-Neighbours classifier trained on hand-labelled tile crops, which the project report found more robust than an OCR-based approach under varied angles and lighting.
- **Robust board detection.** ArUco markers when available, with a contour-based fallback, followed by a perspective warp to a clean 15 × 15 grid.
- **Full Scrabble scoring.** Letter and word multipliers, cross-words formed by a move, blank tiles, and word validation against the TWL06 tournament dictionary.
- **Game tracking.** A scoreboard follows tile counts, player scores and turn history across a whole game.

## How it works

```
photo ─► corner detection ─► perspective warp ─► tile detection ─► KNN letter classifier
                                                                         │
                       scoreboard ◄─ move scoring ◄─ word validation ◄───┘
```

1. **Corner detection**: locates the board with ArUco fiducial markers, falling back to contour detection.
2. **Perspective correction**: warps the board into a square, axis-aligned image.
3. **Tile detection**: finds letter tiles with adaptive thresholding and contour analysis.
4. **Letter classification**: an OpenCV KNN model trained on hand-labelled tile images (`data/training/a…z`).
5. **Blank detection**: flags blank tiles by comparing pixel variance with neighbouring cells (Z-score outlier test).
6. **Scoring**: applies the standard multiplier grid and validates words against TWL06.
7. **Scoreboard**: tracks scores and turn history across a game.

## Results

| Metric | Value | Source |
|---|---|---|
| Letter classification accuracy (KNN, validation set) | **≈ 72%** | Project report, Section 5.4 |
| Board images in the dataset | 55 photos (`data/raw/`) | Repository |

Most errors came from visually similar letters and difficult lighting. The report discusses these and proposes a CNN classifier as the next step.

## Team

| Member | Contribution |
|---|---|
| **Azizbek Urmonov** | KNN letter classifier, scoring logic, end-to-end pipeline integration |
| Haci Mustafa Demir | Data collection, preprocessing, board segmentation |

---

## Project Structure

```
scrabble-move-predictor/
├── src/                        # Core source modules
│   ├── configs.py              # All tunable hyperparameters
│   ├── corner_finder.py        # ArUco + contour board-corner detection
│   ├── perspective.py          # 4-stage perspective warp
│   ├── letter_finder.py        # Contour-based tile locator
│   ├── letter_model.py         # KNN classifier (train + inference)
│   ├── blank_finder.py         # Blank-tile detector
│   ├── board.py                # Board state, diff, validation, scoring
│   ├── scoring.py              # Letter points and multiplier tables
│   ├── scoreboard.py           # Multi-player score tracker
│   ├── twl.py                  # TWL06 DAWG dictionary (self-contained)
│   └── util.py                 # Shared geometry helpers
│
├── notebooks/
│   ├── main.ipynb              # End-to-end pipeline demo
│   ├── exploration/            # Research and prototyping notebooks
│   │   ├── coordinate_detection.ipynb
│   │   ├── hough_transformation.ipynb
│   │   ├── image_segmentation.ipynb
│   │   ├── image_transformation.ipynb
│   │   ├── perspective_transform.ipynb
│   │   ├── playground_ocr.ipynb
│   │   ├── tesseract_ocr.ipynb
│   │   └── tile_detection.ipynb
│   └── assets/                 # Sample images and notebook outputs
│       ├── sample.jpg
│       ├── output_images/
│       └── cropped_tiles/
│
├── data/
│   ├── raw/                    # 55 raw board photos (img_1.jpg … img_55.jpg)
│   ├── training/               # KNN training images, one folder per character
│   │   ├── model.yml           # Pre-trained OpenCV KNN model
│   │   ├── 0/                  # Blank/star tile samples
│   │   └── a/ … z/             # Letter tile samples
│   └── dictionary/
│       └── scrabble_words.txt  # Full word list (backup; twl.py is self-contained)
│
├── Report/
│   ├── template.tex            # LaTeX report template
│   └── Final_report{Scrabble}.pdf
│
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/u-azizbek/scrabble-move-predictor.git
cd scrabble-move-predictor
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install opencv-contrib-python matplotlib
```

> **Note:** `requirements.txt` does not list OpenCV. Install `opencv-contrib-python` (rather than `opencv-python`), because ArUco marker detection lives in the contrib modules.

---

## Running the Pipeline

Open `notebooks/main.ipynb` in Jupyter or VS Code.

The first cell adds `src/` to the Python path automatically. Update `image_path` in the second cell to point to your board image (or use one from `data/raw/`):

```python
image_path = "../data/raw/img_1.jpg"
```

Then run all cells in order.

---

## Training the Letter Classifier

Training data lives in `data/training/<letter>/`. Each subfolder contains `.png` patches of that character cropped from real board images. The `0/` folder holds blank/star tile samples.

To retrain the KNN model from the existing data:

```python
from src.letter_model import LetterModelTrainer
trainer = LetterModelTrainer()
trainer.load_dataset_samples()
trainer.save()   # writes data/training/model.yml
```

To collect new training samples interactively, set `TRAIN = True` in `src/configs.py` before running `main.ipynb`.

---

## Configuration

All pipeline parameters are centralised in `src/configs.py`:

| Parameter | Description |
|---|---|
| `CAPTURE_WIDTH / HEIGHT` | Camera resolution |
| `LETTER_SIZE` | Cell size in pixels after warp |
| `CORNER_*` | Corner detection thresholds |
| `BLANK_*` | Blank-tile detection thresholds |
| `BOARD_SIZE` | Board dimension (15 × 15) |

---

## Dependencies

Key libraries (see `requirements.txt` for pinned versions):

- `opencv-python` / `opencv-contrib-python` — image processing and KNN classifier
- `numpy` — array operations
- `torch` — listed in requirements but not used by the current KNN pipeline; reserved for a future CNN classifier
- `pandas` — data utilities
- `matplotlib` — visualisation

---

## Acknowledgements

Developed for the Applied AI Lab at Universität Passau by Azizbek Urmonov and Haci Mustafa Demir.
