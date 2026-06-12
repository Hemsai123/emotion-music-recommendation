"""
app.py
──────
Flask application — Emotion Music Recommendation System v2
"""

import os
import logging
from flask import Flask, render_template, Response, jsonify

from camera import (
    VideoCamera,
    get_current_emotion,
    get_emotion_probs,
    get_music_recommendations,
    get_session_stats,
    EMOTION_LABELS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "emomuzik-2024")

_camera: VideoCamera | None = None


def _get_camera() -> VideoCamera:
    global _camera
    if _camera is None:
        _camera = VideoCamera()
    return _camera


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


def _gen_frames(cam: VideoCamera):
    while True:
        try:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + cam.get_frame()
                + b"\r\n\r\n"
            )
        except Exception as exc:
            logger.error("Frame gen error: %s", exc)
            break


@app.route("/video_feed")
def video_feed():
    try:
        cam = _get_camera()
        return Response(
            _gen_frames(cam),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )
    except Exception as exc:
        logger.error("video_feed: %s", exc)
        return jsonify({"error": str(exc)}), 500


@app.route("/api/state")
def api_state():
    """
    Single JSON endpoint the frontend polls (800 ms interval).
    Returns:
      emotion      – current smoothed label
      probs        – list[7] softmax probabilities
      songs        – list of song dicts (Name, Artist, Album, SpotifyURL)
      stats        – session statistics
      emotion_meta – all emotion names + indices for chart labels
    """
    emotion = get_current_emotion()
    probs   = get_emotion_probs()
    songs   = get_music_recommendations(emotion, n=15)
    stats   = get_session_stats()
    return jsonify({
        "emotion":      emotion,
        "probs":        probs,
        "songs":        songs,
        "stats":        stats,
        "labels":       list(EMOTION_LABELS.values()),
    })


@app.route("/api/stop", methods=["POST"])
def api_stop():
    global _camera
    try:
        if _camera:
            _camera.release()
            _camera = None
        return jsonify({"status": "stopped"})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ── Error handlers ────────────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(_):
    return render_template("index.html"), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": str(e)}), 500


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("🎵 Emotion Music Recommendation System starting…")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
