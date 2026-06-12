"""
emotion_detector.py
───────────────────
Accuracy improvements over the original:

1.  CLAHE pre-processing   – compensates for poor lighting that flattens
                             facial features and biases toward Neutral
2.  Temporal smoothing     – 15-frame majority vote eliminates prediction
                             flickering and "stuck on Neutral" frames
3.  Confidence gating      – only add to history when confidence ≥ 28%
                             OR when the prediction is non-Neutral
4.  History bias reset     – resets when face disappears between frames
5.  Dual-load strategy     – tries full SavedModel first, then
                             weights-only into rebuilt architecture,
                             so it works across TF 2.x versions
"""

import os
import logging
import collections

import cv2
import numpy as np

logger = logging.getLogger(__name__)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.h5")

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

SMOOTHING_WINDOW    = 15   # frames to smooth over
CONFIDENCE_THRESH   = 0.28 # minimum confidence to count toward history
NEUTRAL_IDX         = 4


class EmotionDetector:
    """
    CNN facial emotion classifier with temporal smoothing + CLAHE.

    Why Neutral is over-detected in the wild
    -----------------------------------------
    The FER-2013 training set has ~20 % Neutral images, making it the
    most common class.  At inference, two extra factors push toward Neutral:

      a) Sub-optimal lighting flattens micro-expressions →
         CLAHE (Contrast Limited Adaptive Histogram Equalization)
         redistributes local contrast so features become sharper.

      b) Brief neutral micro-transitions between expressions →
         Temporal majority vote suppresses momentary dips.

    Both are applied here.
    """

    NUM_CLASSES = 7

    def __init__(self, model_path: str = MODEL_PATH):
        self._model  = self._load_model(model_path)
        # CLAHE: moderate clip (2.0) on 8×8 tiles is best for faces
        self._clahe  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._history: collections.deque[int] = collections.deque(
            [NEUTRAL_IDX] * SMOOTHING_WINDOW, maxlen=SMOOTHING_WINDOW
        )

    # ── Architecture ─────────────────────────────────────────────────────────

    @staticmethod
    def _build_architecture():
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import (
            Conv2D, MaxPooling2D, Dropout, Flatten, Dense,
        )
        return Sequential([
            Conv2D(32, (3, 3), activation="relu", input_shape=(48, 48, 1)),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            Flatten(),
            Dense(1024, activation="relu"),
            Dropout(0.5),
            Dense(7, activation="softmax"),
        ])

    def _load_model(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model not found at '{path}'.\n"
                "Run `python train.py` to generate it, or download the "
                "pre-trained weights from the project repository."
            )
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")

        # Attempt 1: full SavedModel / legacy HDF5
        try:
            model = tf.keras.models.load_model(path)
            logger.info("Model loaded (full) from '%s'", path)
            return model
        except Exception as e1:
            logger.warning("Full-model load failed (%s) – weights-only…", e1)

        # Attempt 2: rebuild architecture + load weights
        try:
            model = self._build_architecture()
            model.load_weights(path)
            logger.info("Model loaded (weights-only) from '%s'", path)
            return model
        except Exception as e2:
            raise RuntimeError(
                f"Cannot load model from '{path}'.\n"
                f"  Full model error  : {e1}\n"
                f"  Weights-only error: {e2}"
            ) from e2

    # ── Pre-processing ────────────────────────────────────────────────────────

    def _preprocess(self, roi_gray: np.ndarray) -> np.ndarray:
        """
        Pipeline:
          1. CLAHE  – boost local contrast to reveal micro-expressions
          2. Resize – 48×48 (model input size)
          3. Normalise – float32 in [0, 1]
          4. Add dims  – (1, 48, 48, 1)
        """
        enhanced = self._clahe.apply(roi_gray)
        resized  = cv2.resize(enhanced, (48, 48), interpolation=cv2.INTER_AREA)
        normed   = resized.astype("float32") / 255.0
        return np.expand_dims(normed, axis=(0, -1))   # (1, 48, 48, 1)

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_raw(self, roi_gray: np.ndarray) -> tuple:
        """Single-frame inference. Returns (idx, confidence, probs_list)."""
        try:
            tensor = self._preprocess(roi_gray)
            probs  = self._model.predict(tensor, verbose=0)[0]
            idx    = int(np.argmax(probs))
            conf   = float(probs[idx])
            return idx, conf, probs.tolist()
        except Exception as exc:
            logger.error("predict_raw: %s", exc)
            return NEUTRAL_IDX, 0.0, [0.0] * self.NUM_CLASSES

    def predict(self, roi_gray: np.ndarray) -> tuple:
        """
        Smoothed prediction via rolling majority vote.

        Rules
        -----
        - If confidence >= CONFIDENCE_THRESH: always add to history
        - If confidence < threshold AND prediction is non-Neutral: still
          add (reward non-Neutral signals to fight the class imbalance)
        - If confidence < threshold AND prediction IS Neutral: skip
          (don't reinforce low-certainty Neutral frames)

        Returns (smoothed_idx, raw_confidence, probs_list)
        """
        idx, conf, probs = self.predict_raw(roi_gray)

        add = conf >= CONFIDENCE_THRESH or idx != NEUTRAL_IDX
        if add:
            self._history.append(idx)

        smoothed = collections.Counter(self._history).most_common(1)[0][0]
        return smoothed, conf, probs

    def reset_history(self):
        """Call when face disappears so stale history doesn't bleed into new detection."""
        self._history.clear()
        self._history.extend([NEUTRAL_IDX] * SMOOTHING_WINDOW)
