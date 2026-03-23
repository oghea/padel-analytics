# Padel Analytics — Tech Overview

## System Architecture

```
Video Upload → Court Detection → Tracking Pipeline → Analysis → Dashboard
```

---

## Features & Tech

### Court Detection (Auto)
- **YOLO Pose Model** — detects 12 court keypoints from the first frame
- **Homography** — transforms video coordinates to real court coordinates (meters)
- Falls back to manual confirmation if confidence is low

### Player Tracking
- **YOLOv8m** — detects player bounding boxes
- **ByteTrack** (via supervision) — assigns consistent IDs across frames
- Filtered by court polygon to ignore spectators

### Player Pose Estimation
- **YOLOv8 Pose** — detects 13 body joints per player (head, shoulders, elbows, hands, torso, knees, feet)
- Used for shot classification (hand position relative to head/shoulder)

### Ball Tracking
- **TrackNet** — specialized CNN for small ball detection across frame sequences
- **InpaintNet** — fills in missing ball positions using trajectory prediction

### Ball Velocity Estimation
- Takes two frames selected by the user
- Projects ball positions to court plane via homography
- Calculates speed in m/s and km/h

### Shot Classification (Rule-Based)
- **Pass 1 — Impact Detection**: finds frames where ball reverses direction near a player with arm motion
- **Pass 2 — Classification**: categorizes each hit based on:
  - Hand position (above head → Smash, above shoulder → Bandeja/Vibora)
  - Ball vertical movement in pixels (going up → Lob)
  - Player court position (net zone → Volley, baseline → Drive)
- Known limitation: accuracy is limited without 3D data or a trained model

### 2D Court Projection
- **OpenCV findHomography** — maps 12 court keypoints to a top-down view
- All player/ball positions converted to real-world meters
- Mini-court overlay drawn on annotated video

### Court Position Animation
- **Plotly Animation Frames** — shows player movement over time with play/pause
- Color-coded by velocity, capped at 30s windows

---

## Tech Stack

| Category | Technology |
|----------|-----------|
| UI | Streamlit |
| CV Models | Ultralytics YOLOv8, TrackNet, InpaintNet |
| Deep Learning | PyTorch |
| Image Processing | OpenCV |
| Object Tracking | supervision (ByteTrack) |
| Visualization | Plotly |
| Data | Pandas, NumPy |
| Video Processing | ffmpeg |
| Inference Device | MPS (Apple Silicon) / CUDA / CPU |

---

## Data Flow

```
Video (mp4)
  ↓ ffmpeg transcode
  ↓
Court Keypoints (YOLO) ─────────────────────┐
  ↓                                          │
Player Detection (YOLOv8 + ByteTrack)        │
  ↓                                          │
Player Pose (YOLOv8 Pose)                    │
  ↓                                          │
Ball Detection (TrackNet + InpaintNet)       │
  ↓                                          │
Shot Classification (rule-based) ←───────────┘
  ↓                                  (homography)
Annotated Video + Analytics DataFrame
  ↓
Streamlit Dashboard
  ├── Side-by-side video (original + annotated)
  ├── Player stats (distance, velocity)
  ├── Velocity charts
  ├── Court position heatmap + animation
  ├── Shot distribution table + timeline
  └── Ball velocity estimator
```
