# Real-Time Smile & Eye Tracking System

A real-time computer vision application that overlays a 468-point facial landmark mask, detects smiles, and determines left/right eye openness using [MediaPipe FaceMesh](https://ai.google.dev/edge/mediapipe/solutions/vision/face_mesh).  
The system runs at ~30 FPS on consumer hardware, with accuracy of ~91% for smile detection and ~95% for eye state detection in informal multi-subject testing.

---

## Features
- 🟦 **468-point facial landmark mask** rendered in teal with semi-transparent overlay  
- 💚 **Highlighted mouth corners** in lime green for clear smile tracking  
- 🙂 **Smile detection** using geometric ratios of lip landmarks, calibrated per user  
- 👀 **Eye state detection** (open/closed) using Eye Aspect Ratio (EAR), separately tracked for left and right eyes  
- 📊 **On-screen metrics**: FPS, smile score & thresholds, left/right eye EAR values and states  
- 📸 **Snapshot capture & logging**: press `s` to save a frame and log predictions to CSV  
- 🕒 **Per-user calibration** (~3s neutral face/eyes open) to boost accuracy and reduce false positives  

---


## Tech Stack
- **Python 3.9–3.12**  
- [OpenCV](https://opencv.org/) – video capture, rendering, HUD overlays  
- [MediaPipe](https://ai.google.dev/edge/mediapipe/) – facial landmark detection  
- **CSV logging** – export predictions and snapshots for analysis  

---

## Installation

```bash
git clone https://github.com/yourusername/smile-eye-tracking.git
cd smile-eye-tracking
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

---

## Usage

```bash
python smile_eye_tracking.py
```