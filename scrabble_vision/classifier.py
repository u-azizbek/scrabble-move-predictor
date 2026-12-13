"""Letter classifier: HOG + low-resolution pixel features with an RBF support vector machine.

It is trained on the labelled tile crops in data/training/<letter>/*.png. Training takes
about a second, so the model is trained on first use rather than stored as a binary file.
"""
from __future__ import annotations

import string
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from sklearn.svm import SVC

from .tiles import GLYPH_SIZE, normalize_glyph

DEFAULT_TRAINING_DIR = Path(__file__).resolve().parents[1] / "data" / "training"
LETTERS = tuple(string.ascii_lowercase)

_HOG = cv2.HOGDescriptor((GLYPH_SIZE, GLYPH_SIZE), (12, 12), (6, 6), (6, 6), 9)


def glyph_features(glyph: np.ndarray) -> np.ndarray:
    hog = _HOG.compute(glyph).ravel()
    pixels = cv2.resize(glyph, (12, 12), interpolation=cv2.INTER_AREA).ravel() / 255.0
    return np.concatenate([hog, pixels]).astype(np.float32)


def load_training_set(directory: Path = DEFAULT_TRAINING_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Features and labels for every letter image under `directory`."""
    features, labels = [], []
    for letter in LETTERS:
        for path in sorted((directory / letter).glob("*.png")):
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            glyph = normalize_glyph((image > 100).astype(np.uint8) * 255)
            if glyph is not None:
                features.append(glyph_features(glyph))
                labels.append(letter)
    if not labels:
        raise FileNotFoundError(f"no training images found in {directory}")
    return np.array(features), np.array(labels)


class LetterClassifier:
    def __init__(self, C: float = 10.0):
        self.model = SVC(C=C, gamma="scale", decision_function_shape="ovr")

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "LetterClassifier":
        self.model.fit(features, labels)
        return self

    def predict(self, glyphs: list[np.ndarray]) -> list[tuple[str, float]]:
        """(letter, confidence) for each normalised glyph.

        Confidence is 1 - exp(-gap), where gap is the distance between the best and the
        second-best one-vs-rest decision value: near 0 when two letters tie, near 1 when
        the winner is clear. It is a ranking signal, not a calibrated probability.
        """
        if not glyphs:
            return []
        features = np.stack([glyph_features(g) for g in glyphs])
        labels = self.model.predict(features)
        scores = np.sort(self.model.decision_function(features), axis=1)
        gaps = scores[:, -1] - scores[:, -2]
        return [(str(label), float(1 - np.exp(-gap))) for label, gap in zip(labels, gaps)]


@lru_cache(maxsize=2)
def default_classifier(directory: str = str(DEFAULT_TRAINING_DIR)) -> LetterClassifier:
    features, labels = load_training_set(Path(directory))
    return LetterClassifier().fit(features, labels)
