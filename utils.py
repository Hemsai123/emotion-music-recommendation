"""
utils.py
────────
Shared utility helpers for the Emotion Music Recommendation System.
"""

import os
import logging
import random

import pandas as pd

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ─── CSV helpers ─────────────────────────────────────────────────────────────

def load_song_csv(path: str) -> pd.DataFrame:
    """
    Safely load a song CSV, returning an empty DataFrame on failure.
    Always returns columns: Name, Album, Artist.
    """
    try:
        df = pd.read_csv(path, index_col=0)
        for col in ["Name", "Album", "Artist"]:
            if col not in df.columns:
                df[col] = ""
        return df[["Name", "Album", "Artist"]].dropna(how="all")
    except FileNotFoundError:
        logger.error("Song CSV not found: %s", path)
        return pd.DataFrame(columns=["Name", "Album", "Artist"])
    except pd.errors.EmptyDataError:
        logger.warning("Empty CSV: %s", path)
        return pd.DataFrame(columns=["Name", "Album", "Artist"])
    except Exception as exc:
        logger.error("Unexpected error loading CSV '%s': %s", path, exc)
        return pd.DataFrame(columns=["Name", "Album", "Artist"])


def get_random_songs(df: pd.DataFrame, n: int = 10) -> list[dict]:
    """
    Return up to *n* randomly-sampled songs from *df* as a list of dicts.
    If the dataframe has fewer than *n* rows, all rows are returned.
    """
    if df.empty:
        return []
    sample_size = min(n, len(df))
    return df.sample(sample_size).to_dict(orient="records")


# ─── Path helpers ─────────────────────────────────────────────────────────────

def project_path(*parts: str) -> str:
    """Return an absolute path relative to the project root."""
    return os.path.join(BASE_DIR, *parts)


def verify_required_files() -> list[str]:
    """
    Check that all required files exist.
    Returns a list of missing file paths (empty = all OK).
    """
    required = [
        project_path("model.h5"),
        project_path("haarcascade_frontalface_default.xml"),
    ]
    song_emotions = ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"]
    for emotion in song_emotions:
        required.append(project_path("songs", f"{emotion}.csv"))

    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        for p in missing:
            logger.warning("Required file missing: %s", p)
    return missing


# ─── Emoji helpers ────────────────────────────────────────────────────────────

EMOTION_EMOJI = {
    "Angry":     "😡",
    "Disgusted": "🤢",
    "Fearful":   "😨",
    "Happy":     "😄",
    "Neutral":   "😐",
    "Sad":       "😢",
    "Surprised": "😲",
}

EMOTION_COLOR = {
    "Angry":     "#FF4757",
    "Disgusted": "#5F27CD",
    "Fearful":   "#576574",
    "Happy":     "#FFC312",
    "Neutral":   "#48DBFB",
    "Sad":       "#54A0FF",
    "Surprised": "#FF9F43",
}


def emotion_emoji(emotion: str) -> str:
    """Return the emoji for *emotion*, defaulting to 😐."""
    return EMOTION_EMOJI.get(emotion, "😐")


def emotion_color(emotion: str) -> str:
    """Return a CSS hex color for *emotion*."""
    return EMOTION_COLOR.get(emotion, "#48DBFB")
