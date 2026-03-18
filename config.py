""" General configurations for main.py """

import os
import shutil
from datetime import datetime
from pathlib import Path

HISTORY_DIR = "./history"


def get_history_dir(video_path: str) -> str:
    """Create and return a timestamped history subfolder for a video."""
    video_name = Path(video_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    history_dir = os.path.join(HISTORY_DIR, f"{video_name}_{timestamp}")
    os.makedirs(history_dir, exist_ok=True)
    return history_dir


def save_to_history(video_path: str, cache_dir: str = "./cache") -> str:
    """Copy all cache files and results into a new history subfolder. Returns the history path."""
    history_dir = get_history_dir(video_path)

    # Copy all cache JSON files
    if os.path.isdir(cache_dir):
        for f in os.listdir(cache_dir):
            if f.endswith(".json"):
                shutil.copy2(os.path.join(cache_dir, f), os.path.join(history_dir, f))

    # Copy results video, data CSV, and encoded source video if they exist
    for extra in ["results.mp4", "data.csv", "tmp.mp4"]:
        if os.path.exists(extra):
            shutil.copy2(extra, os.path.join(history_dir, extra))

    # Save original video path for reference
    with open(os.path.join(history_dir, "metadata.txt"), "w") as f:
        f.write(f"source_video={video_path}\n")
        f.write(f"analyzed_at={datetime.now().isoformat()}\n")

    print(f"📁 Analysis saved to {history_dir}")
    return history_dir


def list_history() -> list[dict]:
    """List all past analyses from the history folder."""
    entries = []
    if not os.path.isdir(HISTORY_DIR):
        return entries
    for folder in sorted(os.listdir(HISTORY_DIR), reverse=True):
        folder_path = os.path.join(HISTORY_DIR, folder)
        if os.path.isdir(folder_path):
            metadata_path = os.path.join(folder_path, "metadata.txt")
            source_video = folder  # fallback
            analyzed_at = ""
            if os.path.exists(metadata_path):
                with open(metadata_path) as f:
                    for line in f:
                        if line.startswith("source_video="):
                            source_video = line.strip().split("=", 1)[1]
                        elif line.startswith("analyzed_at="):
                            analyzed_at = line.strip().split("=", 1)[1]
            entries.append({
                "name": folder,
                "path": folder_path,
                "source_video": source_video,
                "analyzed_at": analyzed_at,
            })
    return entries


def load_from_history(history_path: str, cache_dir: str = "./cache"):
    """Load a past analysis by copying its files back into the active cache folder."""
    os.makedirs(cache_dir, exist_ok=True)
    # Clear current cache
    for f in os.listdir(cache_dir):
        fp = os.path.join(cache_dir, f)
        if os.path.isfile(fp):
            os.remove(fp)
    # Copy history files into cache
    for f in os.listdir(history_path):
        src = os.path.join(history_path, f)
        if os.path.isfile(src) and f.endswith(".json"):
            shutil.copy2(src, os.path.join(cache_dir, f))
    # Copy results video if it exists
    results_src = os.path.join(history_path, "results.mp4")
    if os.path.exists(results_src):
        shutil.copy2(results_src, "results.mp4")
    # Copy data.csv if it exists
    data_src = os.path.join(history_path, "data.csv")
    if os.path.exists(data_src):
        shutil.copy2(data_src, "data.csv")
    # Copy tmp.mp4 (encoded source video) if it exists
    tmp_src = os.path.join(history_path, "tmp.mp4")
    if os.path.exists(tmp_src):
        shutil.copy2(tmp_src, "tmp.mp4")
    print(f"📂 Loaded analysis from {history_path}")


# Device for inference: "auto", "cuda", "mps", or "cpu"
# "auto" will pick the best available device
DEVICE = "mps"

# Input video path
INPUT_VIDEO_PATH = "./examples/videos/rally.mp4"

# Inference video path
OUTPUT_VIDEO_PATH = "results.mp4"

# True to collect 2d projection data
COLLECT_DATA = True
# Collected data path
COLLECT_DATA_PATH = "data.csv"

# Maximum number of frames to be analysed
MAX_FRAMES = None

# Fixed court keypoints´
FIXED_COURT_KEYPOINTS_LOAD_PATH = "./cache/fixed_keypoints_detection.json"
FIXED_COURT_KEYPOINTS_SAVE_PATH = "./cache/fixed_keypoints_detection.json"

# Players tracker
PLAYERS_TRACKER_MODEL = "./weights/players_detection/yolov8m.pt"
PLAYERS_TRACKER_BATCH_SIZE = 8
PLAYERS_TRACKER_ANNOTATOR = "rectangle_bounding_box"
PLAYERS_TRACKER_LOAD_PATH = "./cache/players_detections.json"
PLAYERS_TRACKER_SAVE_PATH = "./cache/players_detections.json"

# Players keypoints tracker
PLAYERS_KEYPOINTS_TRACKER_MODEL = "./weights/players_keypoints_detection/best.pt"
PLAYERS_KEYPOINTS_TRACKER_TRAIN_IMAGE_SIZE = 1280
PLAYERS_KEYPOINTS_TRACKER_BATCH_SIZE = 8
PLAYERS_KEYPOINTS_TRACKER_LOAD_PATH = "./cache/players_keypoints_detections.json"
PLAYERS_KEYPOINTS_TRACKER_SAVE_PATH = "./cache/players_keypoints_detections.json"

# Ball tracker
BALL_TRACKER_MODEL = "./weights/ball_detection/TrackNet_best.pt"
BALL_TRACKER_INPAINT_MODEL = "./weights/ball_detection/InpaintNet_best.pt"
BALL_TRACKER_BATCH_SIZE = 8
BALL_TRACKER_MEDIAN_MAX_SAMPLE_NUM = 400
BALL_TRACKER_LOAD_PATH = "./cache/ball_detections.json"
BALL_TRACKER_SAVE_PATH = "./cache/ball_detections.json"

# Court keypoints tracker
KEYPOINTS_TRACKER_MODEL = "./weights/court_keypoints_detection/best.pt"
KEYPOINTS_TRACKER_BATCH_SIZE = 8
KEYPOINTS_TRACKER_MODEL_TYPE = "yolo"
KEYPOINTS_TRACKER_LOAD_PATH = None
KEYPOINTS_TRACKER_SAVE_PATH = None # "./cache/keypoints_detections.json"

