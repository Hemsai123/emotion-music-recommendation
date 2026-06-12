"""
camera.py
─────────
Webcam capture · face detection · emotion inference · music lookup.

Accuracy improvements
─────────────────────
- Uses largest detected face only (avoids background clutter)
- Haar cascade tuned: scaleFactor=1.25, minNeighbors=6, minSize=(48,48)
  (reduces false-positive "faces" that push toward Neutral)
- Resets smoothing history on face-loss to avoid stale Neutral bleed
- Returns full probability vector for the frontend confidence chart

SpotifyURL
──────────
CSVs include a SpotifyURL column (Spotify search link per song).
Falls back to constructing a search URL if column is absent.
"""

import os
import time
import logging
import threading
import collections
import urllib.parse

import cv2
import numpy as np
import pandas as pd

from emotion_detector import EmotionDetector

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

EMOTION_LABELS = {
    0: "Angry",
    1: "Disgusted",
    2: "Fearful",
    3: "Happy",
    4: "Neutral",
    5: "Sad",
    6: "Surprised",
}

# BGR colours for OpenCV annotation
EMOTION_COLORS_BGR = {
    "Angry":     (71,  71,  255),
    "Disgusted": (200, 100, 200),
    "Fearful":   (163, 140, 119),
    "Happy":     (18,  195, 255),
    "Neutral":   (255, 200,  72),
    "Sad":       (255, 160,  84),
    "Surprised": (67,  159, 255),
}

MUSIC_CSV_MAP = {
    label: os.path.join(BASE_DIR, "songs", f"{label.lower()}.csv")
    for label in EMOTION_LABELS.values()
}

HAAR_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")

# ── Shared state (thread-safe) ────────────────────────────────────────────────

_lock             = threading.Lock()
_current_emotion  = "Neutral"
_current_probs    = [0.0] * 7
_emotion_counts   = collections.Counter()
_session_start    = time.time()
_face_detected    = False


def _set_state(emotion: str, probs: list, face: bool) -> None:
    global _current_emotion, _current_probs, _face_detected
    with _lock:
        _current_emotion = emotion
        _current_probs   = probs
        _face_detected   = face
        if face:
            _emotion_counts[emotion] += 1


def get_current_emotion() -> str:
    with _lock:
        return _current_emotion


def get_emotion_probs() -> list:
    with _lock:
        return list(_current_probs)


def get_session_stats() -> dict:
    with _lock:
        elapsed  = int(time.time() - _session_start)
        total    = sum(_emotion_counts.values()) or 1
        dominant = (
            _emotion_counts.most_common(1)[0][0]
            if _emotion_counts else "Neutral"
        )
        return {
            "uptime_s":      elapsed,
            "total_frames":  total,
            "dominant":      dominant,
            "counts":        dict(_emotion_counts),
            "face_detected": _face_detected,
        }


# ── Music recommendation ──────────────────────────────────────────────────────

def _spotify_fallback(name: str, artist: str) -> str:
    q = urllib.parse.quote(f"{name} {artist}".strip())
    return f"https://open.spotify.com/search/{q}"


def get_music_recommendations(emotion: str, n: int = 15) -> list:
    """
    Load up to *n* randomly-sampled songs for *emotion*.
    Always includes a SpotifyURL (from CSV or constructed as fallback).
    """
    path = MUSIC_CSV_MAP.get(emotion, MUSIC_CSV_MAP["Neutral"])
    try:
        df = pd.read_csv(path, index_col=0)
        needed = [c for c in ["Name", "Album", "Artist"] if c in df.columns]
        df = df[needed].dropna(subset=["Name"])

        # Construct SpotifyURL if column not present
        if "SpotifyURL" not in df.columns:
            df["SpotifyURL"] = df.apply(
                lambda r: _spotify_fallback(r.get("Name",""), r.get("Artist","")),
                axis=1
            )
        else:
            # Fill any missing URLs
            mask = df["SpotifyURL"].isna() | (df["SpotifyURL"].str.strip() == "")
            df.loc[mask, "SpotifyURL"] = df.loc[mask].apply(
                lambda r: _spotify_fallback(r.get("Name",""), r.get("Artist","")),
                axis=1
            )

        sample = df.sample(min(n, len(df))).reset_index(drop=True)
        return sample.to_dict(orient="records")

    except Exception as exc:
        logger.error("music_rec error '%s': %s", emotion, exc)
        return []


# ── VideoCamera ───────────────────────────────────────────────────────────────

class VideoCamera:
    """
    Background-threaded webcam reader with:
      - Haar cascade face detection
      - EmotionDetector inference (CLAHE + temporal smoothing)
      - Annotated MJPEG output
    """

    def __init__(self, src: int = 0):
        self._detector  = EmotionDetector()
        self._cascade   = self._load_cascade()
        self._cap       = self._open_camera(src)
        self._raw_frame = None
        self._frame_lock= threading.Lock()
        self._stopped   = False
        self._thread    = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        logger.info("VideoCamera ready (src=%d)", src)

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _load_cascade() -> cv2.CascadeClassifier:
        c = cv2.CascadeClassifier(HAAR_PATH)
        if c.empty():
            raise RuntimeError(f"Haar cascade not found: {HAAR_PATH}")
        return c

    @staticmethod
    def _open_camera(src: int) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap

    def _reader(self) -> None:
        while not self._stopped:
            ok, frame = self._cap.read()
            if ok:
                with self._frame_lock:
                    self._raw_frame = frame

    # ── public API ────────────────────────────────────────────────────────────

    def get_frame(self) -> bytes:
        with self._frame_lock:
            raw = self._raw_frame

        if raw is None:
            return self._blank("Initialising camera…")

        try:
            frame = cv2.resize(raw.copy(), (640, 480))
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Tuned cascade parameters to reduce false positives
            faces = self._cascade.detectMultiScale(
                gray,
                scaleFactor=1.25,
                minNeighbors=6,
                minSize=(48, 48),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )

            if len(faces) == 0:
                _set_state(get_current_emotion(), _current_probs, False)
                self._detector.reset_history()
                cv2.putText(
                    frame, "Position your face in frame",
                    (16, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 190, 255), 2, cv2.LINE_AA,
                )
            else:
                # Pick the largest face (most prominent / closest to camera)
                x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
                roi         = gray[y: y + h, x: x + w]
                idx, conf, probs = self._detector.predict(roi)
                emotion          = EMOTION_LABELS[idx]
                color_bgr        = EMOTION_COLORS_BGR.get(emotion, (255, 255, 255))

                _set_state(emotion, probs, True)

                # Face bounding box
                cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 10), color_bgr, 2)

                # Label background pill
                label = f"{emotion}  {conf:.0%}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(frame, (x, y - 54), (x + tw + 10, y - 26), color_bgr, -1)
                cv2.putText(frame, label, (x + 5, y - 33),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (15, 15, 15), 2, cv2.LINE_AA)

                # Confidence bar below face
                filled = int(w * conf)
                cv2.rectangle(frame, (x, y + h + 4), (x + w, y + h + 12), (45, 45, 45), -1)
                cv2.rectangle(frame, (x, y + h + 4), (x + filled, y + h + 12), color_bgr, -1)

            _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
            return jpeg.tobytes()

        except Exception as exc:
            logger.error("get_frame: %s", exc)
            return self._blank("Processing error")

    def release(self) -> None:
        self._stopped = True
        if self._cap.isOpened():
            self._cap.release()
        logger.info("VideoCamera released")

    @staticmethod
    def _blank(msg: str) -> bytes:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(img, msg, (40, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 190, 255), 2, cv2.LINE_AA)
        _, j = cv2.imencode(".jpg", img)
        return j.tobytes()
