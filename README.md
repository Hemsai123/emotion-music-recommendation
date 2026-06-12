# 🎵 Emotion Music Recommendation System

An AI-powered web app that uses your **webcam**, detects your **facial emotion** in real-time with deep learning, and instantly recommends music that matches your mood.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Real-time emotion detection** | Webcam → face detection → CNN inference at ~30 FPS |
| **7 supported emotions** | Angry · Disgusted · Fearful · Happy · Neutral · Sad · Surprised |
| **Instant music recommendations** | Curated CSV playlists per emotion, updated as your mood changes |
| **Live MJPEG stream** | Annotated video feed with bounding box + confidence score |
| **No external API required** | Fully offline after install — no Spotify credentials needed |
| **Responsive dark-mode UI** | Space Grotesk typography, smooth animations, mobile-friendly |

---

## 🗂 Project Structure

```
Emotion-Music-Recommendation/
│
├── app.py                          # Flask routes & entry point
├── camera.py                       # Webcam capture + emotion state
├── emotion_detector.py             # TF/Keras CNN wrapper
├── utils.py                        # Shared helpers & constants
├── train.py                        # Model training script
│
├── model.h5                        # Pre-trained weights (FER-2013)
├── haarcascade_frontalface_default.xml
│
├── requirements.txt
├── README.md
│
├── songs/
│   ├── angry.csv
│   ├── disgusted.csv
│   ├── fearful.csv
│   ├── happy.csv
│   ├── neutral.csv
│   ├── sad.csv
│   └── surprised.csv
│
├── templates/
│   ├── index.html                  # Main page (live camera + songs)
│   └── result.html                 # Results page
│
└── static/
    ├── css/
    │   └── style.css
    └── images/
```

---

## 🚀 Quick Start

### 1 · Clone or unzip the project

```bash
cd Emotion-Music-Recommendation
```

### 2 · Create a virtual environment

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3 · Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> ⚠️ TensorFlow requires Python 3.9 – 3.11. Verify with `python --version`.

### 4 · Run the app

```bash
python app.py
```

Open your browser at **http://127.0.0.1:5000**

Allow webcam access when prompted. Recommendations update automatically as your expression changes.

---

## 🧠 Training Your Own Model

The pre-trained `model.h5` is included. If you want to retrain:

### 1 · Download the FER-2013 dataset

[https://www.kaggle.com/datasets/msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013)

### 2 · Organise the data

```
data/
├── train/
│   ├── angry/        (3995 images)
│   ├── disgusted/    (436 images)
│   ├── fearful/      (4097 images)
│   ├── happy/        (7215 images)
│   ├── neutral/      (4965 images)
│   ├── sad/          (4830 images)
│   └── surprised/    (3171 images)
└── test/
    └── (same structure, ~25 % of total)
```

### 3 · Train

```bash
python train.py
# Optional arguments:
python train.py --epochs 100 --batch-size 32 --output model.h5
```

Training on a GPU takes ~30 minutes for 75 epochs.  
On CPU expect 4–8 hours.

---

## 🎵 Adding Custom Songs

Each `songs/<emotion>.csv` has columns: **Name, Album, Artist**

```csv
,Name,Album,Artist
0,Blinding Lights,After Hours,The Weeknd
1,Levitating,Future Nostalgia,Dua Lipa
```

Replace or extend any CSV to personalise recommendations.

---

## 🛠 Troubleshooting

| Problem | Solution |
|---|---|
| `Camera unavailable` shown | Allow browser / OS webcam permission; ensure no other app is using the camera |
| `Model weights not found` | Confirm `model.h5` is in the project root; re-download or retrain |
| TensorFlow install error | Use Python 3.9 – 3.11; run `pip install tensorflow==2.13.0` |
| `No face detected` label | Ensure good lighting and face your camera directly |
| Flask port 5000 in use | Run `python app.py` and change port in `app.py` → `port=5001` |
| Import error on Windows (OpenCV) | Install `opencv-python` not `opencv-python-headless` |
| Slow on CPU | Reduce camera resolution in `camera.py` → `cv2.resize(raw, (320, 240))` |

---

## 📦 Technology Stack

- **Python 3.9+**
- **Flask 3** — web framework
- **TensorFlow / Keras** — CNN emotion model
- **OpenCV** — face detection (Haar cascade) + webcam capture
- **pandas** — CSV song loading
- **Bootstrap 5** — responsive layout
- **Space Grotesk / Space Mono** — typography

---

## 📸 Screenshots

Place screenshots in `static/images/` and reference them here.

```
static/images/screenshot-home.png
static/images/screenshot-results.png
```

---

## 📄 License

This project is for educational and personal use.  
FER-2013 dataset: [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/).
