# Scrabble Move Predictor

A computer-vision pipeline that reads a Scrabble board from a photo, identifies all tiles, and scores the current move — no manual input required.

---

## How It Works

1. **Corner detection** — locates the board using ArUco fiducial markers (falls back to contour detection if markers are absent).
2. **Perspective correction** — warps the board region into a clean square image.
3. **Tile detection** — finds letter tiles via adaptive thresholding and contour analysis.
4. **Letter classification** — classifies each tile with an OpenCV KNN model trained on hand-labelled images.
5. **Blank detection** — identifies blank tiles by comparing pixel variance against neighbouring cells (Z-score outlier test).
6. **Scoring** — applies the standard Scrabble letter/word multiplier grid and validates words against the TWL06 tournament dictionary.
7. **Scoreboard** — tracks tile counts, player scores, and turn history across a full game.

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
├── report/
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
git clone <repo-url>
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
```

> **Note:** OpenCV with ArUco support is required. `opencv-contrib-python` is recommended over the base `opencv-python` package if ArUco markers are used.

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
- `torch` — (present in requirements; reserved for future deep-learning classifier)
- `pandas` — data utilities
- `matplotlib` — visualisation

---

## License

This project was developed as part of an Applied AI Lab coursework assignment.
