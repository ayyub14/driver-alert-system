# 🚗 Driver Alert System

**Real-time drowsiness detection using facial landmark analysis**  
OpenCV Haar Cascades · EAR + Head Pose · Flask web dashboard · Audio + visual alerts

---

## Overview

| Attribute          | Value                                          |
|--------------------|------------------------------------------------|
| Detection method   | Eye Aspect Ratio (EAR) + Head Pose + Yawn (MAR) |
| Landmark library   | OpenCV Haar Cascades + Eye ROI Analysis             |
| Processing         | Real-time webcam, ~25–30 FPS (CPU)             |
| Alert levels       | Normal → Warning → Danger                     |
| Alert types        | Visual overlay + audible beep + browser sound  |
| Interface          | Flask web dashboard + standalone OpenCV window |

---

## How It Works

### 1. Eye Aspect Ratio (EAR)
```
EAR = (||p2-p6|| + ||p3-p5||) / (2 × ||p1-p4||)
```
When eyes are open EAR ≈ 0.30–0.35. Closing eyes brings it below **0.22** (configurable).  
If EAR stays below threshold for:
- **20+ frames** (~0.67s) → **WARNING**
- **48+ frames** (~1.6s)  → **DANGER** alert fires

### 2. Head Pose Estimation
Head pitch/yaw/roll computed via **solvePnP** using 6 facial landmarks mapped to a generic 3-D face model.

| Pitch angle | Meaning         | Alert level |
|-------------|-----------------|-------------|
| > −12°      | Head level      | Normal      |
| −12° to −20° | Slight nod     | Warning     |
| < −20°      | Head drooping   | Danger      |

### 3. Yawn Detection (MAR)
Mouth Aspect Ratio measures mouth openness. MAR > 0.60 for 15+ frames triggers a yawn alert.

---

## Project Structure

```
driver-alert-system/
├── app/
│   ├── app.py                  # Flask app + MJPEG streaming
│   └── templates/index.html   # Real-time dashboard
├── utils/
│   ├── detector.py            # Core EAR/MAR/pose engine (MediaPipe)
│   └── alert_manager.py       # Audio/visual alert triggers + cooldown
├── run_standalone.py           # Direct webcam window (no browser)
├── requirements.txt
└── README.md
```

---

## Quick Start

### Install dependencies
```bash
pip install -r requirements.txt
```

### Option A — Web Dashboard (recommended)
```bash
cd app
python app.py
# Open http://localhost:5000
```

### Option B — Standalone OpenCV window
```bash
python run_standalone.py
# Controls: Q=quit  R=reset  A=toggle audio

# Custom settings
python run_standalone.py --cam 0 --ear 0.20 --mar 0.60 --no-audio
```

---

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web dashboard |
| `/video_feed` | GET | MJPEG stream |
| `/stats` | GET | Current metrics JSON |
| `/alert_log` | GET | Recent alert events |
| `/settings` | POST | Update thresholds |
| `/reset` | POST | Reset counters |
| `/health` | GET | Health check |

### `/stats` response example
```json
{
  "ear": 0.287,
  "left_ear": 0.291,
  "right_ear": 0.283,
  "mar": 0.312,
  "pitch": -4.2,
  "yaw": 1.8,
  "roll": -2.1,
  "eye_closed_frames": 0,
  "yawn_frames": 0,
  "alert_level": 0,
  "alert_reason": "",
  "face_detected": true,
  "fps": 28.4,
  "ear_threshold": 0.22,
  "danger_frames": 48
}
```

### Update thresholds
```bash
curl -X POST http://localhost:5000/settings \
  -H "Content-Type: application/json" \
  -d '{"ear_threshold": 0.20, "audio_enabled": true}'
```

---

## Alert Levels

| Level | Status  | EAR condition           | Head pitch | Trigger |
|-------|---------|-------------------------|------------|---------|
| 0     | Normal  | EAR ≥ 0.22              | > −12°     | —       |
| 1     | Warning | EAR < 0.22 for 20 frames| −12°–−20°  | Beep ×1 |
| 2     | Danger  | EAR < 0.22 for 48 frames| < −20°     | Beep ×3 |

---

## Tuning Thresholds

| Driver type | Recommended EAR | Notes |
|-------------|----------------|-------|
| Default     | 0.22            | Works for most people |
| Small eyes  | 0.18–0.20       | Natural EAR is lower |
| Glasses     | 0.20–0.22       | Glare can affect detection |

Use the **Settings sliders** in the dashboard to tune live without restarting.

---

## Resume Bullet

> **Driver Alert System** — Built a real-time drowsiness detection system using facial landmark analysis (MediaPipe FaceMesh, 468 landmarks) to continuously monitor Eye Aspect Ratio (EAR) and head pose for early fatigue identification. Integrated audible and visual alert triggers upon detecting sustained drowsiness, providing timely multi-level warnings to prevent fatigue-related road accidents.

---

## Author

**Ayyub** · [github.com/ayyub14](https://github.com/ayyub14)  
BS Computer Science, PMAS-Arid Agriculture University Rawalpindi (2026)
