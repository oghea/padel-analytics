# Padel Video AI Analytics - Project Documentation

## 1. Purpose
The core objective of this project is to apply advanced computer vision techniques to padel game recordings to extract precise and robust game analytics without the need for wearable sensors or specialized, multi-camera hardware setups. These insights can be utilized in two primary directions:
- **Broadcasting:** Upgrading live or recorded streams with engaging graphical overlays (e.g., ball speed, player distance).
- **Tactical & Coaching:** Empowering coaches and players with actionable data (e.g., heatmaps, positioning errors, velocity analysis) to drive continuous improvement.

## 2. Function
The application analyzes a raw padel match video and generates:
1. **Annotated Video:** A visual representation of the tracked entities (players, ball, and court keypoints).
2. **2D Court Projection:** A top-down mapped view of the players and the ball during the rally.
3. **Data Analytics Output:** Detailed CSV datasets capturing:
   - Position ($X, Y$ coordinates) and velocity of each player and the ball.
   - Distinct stroke identification and subsequent ball velocity.
   - Metrics such as total distance run, mean/max velocities, and acceleration.

## 3. Technology Stack
The platform is built strictly in **Python**, leveraging state-of-the-art AI libraries:
- **Computer Vision & Deep Learning**: 
  - `PyTorch`: The core deep learning framework.
  - `Ultralytics (YOLOv8)`: Used for object detection (players) and pose estimation / keypoints detection.
  - `TrackNet & InpaintNet`: Specialized models utilized for high-speed small object tracking (the padel ball).
- **Video Processing & Tracking**:
  - `OpenCV`: For frame manipulation, perspective transformations (homography), and bounding box annotations.
  - `Supervision`: For efficient video frame generation, polygon filtering, and general tracking utilities.
- **Data Manipulation & User Interface**:
  - `Pandas & NumPy`: For calculating velocities, accelerations, and aggregating spatial data.
  - `Streamlit`: Provides the current interactive web dashboard (`app.py`) for uploading videos and visualizing the resulting data.
  - `Plotly`: Powers the interactive 2D court projections and data-driven charts.

## 4. System Flow
1. **Ingestion**: A video is provided either through the Command Line (`config.py` + `main.py`) or via the Web UI (`app.py`).
2. **Environment Calibration**: The system initializes the court's 2D dimensions. Since cameras might be fixed or variable, the user/system defines up to 12 structural court keypoints.
3. **Tracking Pipeline (`runner.py`)**: The `TrackingRunner` loops through every frame of the video and applies a series of robust models sequentially:
   - **Player Tracker**: Filters detections to keep only entities inside the defined court polygon.
   - **Player Keypoints Tracker**: Estimates user joints and poses (e.g., identifying forehand vs. backhand poses).
   - **Ball Tracker**: Uses TrackNet to capture fast-paced ball trajectories.
   - **Court Keypoints Tracker**: Continuously grounds the camera perspective.
4. **Data Projection (`analytics/projected_court.py`)**: The bounding boxes and keypoints from the 3D camera view are cast onto a 2D top-down plane using homography matrices.
5. **Analytics Extraction (`analytics/data_analytics.py`)**: Frame-by-frame positional data is collected. Velocity and acceleration vectors are derived using the video's FPS and the displacement of coordinates.
6. **Delivery**: Data outputs to `data.csv` and an interactive `.mp4` video with overlayed charts in the Streamlit Dashboard.

---

## 5. Commercialization: Evolving to a Video AI Analytics SaaS Platform
This repository contains a highly valuable AI core. Transforming this local processing script into a marketable Software-as-a-Service (SaaS) platform for Padel clubs, coaches, or broadcast stations is very feasible but requires architectural upgrades.

### Recommended System Architecture for SaaS
To sell this as a platform, the architecture must move from a local synchronous script to an asynchronous cloud environment:

**1. Cloud Infrastructure & GPU Processing (Backend)**
Video AI requires high computing power. 
- Process video asynchronouslly using **FastAPI** coupled with a task queue like **Celery** + **RabbitMQ/Redis**. 
- When a user uploads a video via the platform, the backend assigns the processing job to isolated GPU cloud instances (e.g., AWS EC2 g4dn/g5, Google Cloud, or RunPod).
- Containerize the current Python environment using **Docker** so it easily scales horizontally based on traffic.

**2. Storage & Database**
- **Object Storage (AWS S3)**: Securely host uploaded raw videos, processed output videos, and generated static assets (heatmaps).
- **Relational Database (PostgreSQL)**: Replace the local `.csv` and `.json` cache methodology. Store user accounts, subscription tiers, match metadata, and structured telemetry data (frame-by-frame coordinates).

**3. Frontend User Experience**
- Replace Streamlit with a scalable web framework like **React, Next.js, or Vue.js**. Streamlit is excellent for prototyping but lacks the deep customization, user-session management, and multi-tenant isolation required for commercial software.
- Build a dedicated Coach Dashboard to aggregate stats across multiple players and matches.

**4. Monetization & API Layer (Stripe)**
- Integrate Stripe for subscription billing (e.g., Pay-per-match analyzed, or monthly Pro memberships for unlimited analytics).
- Expose the FastAPI endpoints as a standalone API for Broadcast stations, allowing them to pipe their RTSP camera streams directly into your AI servers and retrieve live overlay metadata.
