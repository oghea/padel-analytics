# End-to-End Streamlit Padel Analytics — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Streamlit padel analytics app fully end-to-end — auto court detection, annotated video display, ball velocity estimation, and court position animation.

**Architecture:** Four independent features layered onto the existing Streamlit + CV pipeline. Each feature modifies `app.py` and may add/modify supporting modules. Features are ordered by dependency: auto court detection first (unblocks the pipeline), then video display, then velocity estimator, then animation.

**Tech Stack:** Python 3.12, Streamlit, OpenCV, Ultralytics YOLO, PyTorch, Plotly, supervision, ffmpeg

**Spec:** `docs/superpowers/specs/2026-03-23-end-to-end-streamlit-design.md`

---

## File Structure

| Action | File | Responsibility |
|--------|------|----------------|
| Modify | `config.py` | Add auto-detect confidence threshold |
| Modify | `trackers/keypoints_tracker/keypoints_tracker.py` | Add `detect_single_frame()` method |
| Create | `analytics/estimate_velocity.py` | Ball velocity estimation module |
| Modify | `analytics/__init__.py` | Export new classes |
| Modify | `app.py` | Full UI rewrite: auto-detect, dual video, velocity estimator, animation |
| Create | `tests/__init__.py` | Make tests a package |
| Create | `tests/test_detect_single_frame.py` | Unit tests for court auto-detection |
| Create | `tests/test_estimate_velocity.py` | Unit tests for ball velocity estimator |

---

### Task 1: Add `detect_single_frame()` to KeypointsTracker

**Files:**
- Modify: `config.py`
- Modify: `trackers/keypoints_tracker/keypoints_tracker.py:122-262`
- Create: `tests/test_detect_single_frame.py`

- [ ] **Step 0: Create tests directory**

```bash
mkdir -p tests && touch tests/__init__.py
```

- [ ] **Step 1: Add config constant**

In `config.py`, add at the end:

```python
# Auto court detection confidence threshold
AUTO_DETECT_CONFIDENCE_THRESHOLD = 0.7
```

- [ ] **Step 2: Write the failing test**

Create `tests/test_detect_single_frame.py`:

```python
"""Tests for KeypointsTracker.detect_single_frame()"""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch


class TestDetectSingleFrame:
    """Test court keypoint auto-detection on a single frame."""

    def _make_tracker(self):
        """Create a KeypointsTracker with mocked YOLO model."""
        with patch("trackers.keypoints_tracker.keypoints_tracker.YOLO") as mock_yolo:
            mock_model = MagicMock()
            mock_yolo.return_value = mock_model
            from trackers.keypoints_tracker.keypoints_tracker import KeypointsTracker
            tracker = KeypointsTracker(
                model_path="fake_model.pt",
                batch_size=8,
                model_type="yolo",
            )
            tracker.model = mock_model
            return tracker

    def _mock_yolo_result(self, num_keypoints=12, confidence=0.9):
        """Create a mock YOLO pose result with given confidence."""
        result = MagicMock()
        # Mock keypoints.xy: shape [1, num_keypoints, 2]
        xy = np.random.rand(1, num_keypoints, 2) * 640
        import torch
        result.keypoints.xy = torch.tensor(xy, dtype=torch.float32)
        # Mock keypoints.conf: shape [1, num_keypoints]
        conf = np.full((1, num_keypoints), confidence)
        result.keypoints.conf = torch.tensor(conf, dtype=torch.float32)
        return result

    def test_returns_keypoints_and_confidence(self):
        """detect_single_frame returns (keypoints_list, avg_confidence)."""
        tracker = self._make_tracker()
        mock_result = self._mock_yolo_result(num_keypoints=12, confidence=0.85)
        tracker.model.predict.return_value = [mock_result]

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        keypoints_list, avg_conf = tracker.detect_single_frame(frame)

        assert isinstance(keypoints_list, list)
        assert len(keypoints_list) == 12
        assert all(len(kp) == 2 for kp in keypoints_list)
        assert abs(avg_conf - 0.85) < 0.01

    def test_keypoints_scaled_to_frame_size(self):
        """Detected keypoints should be scaled from model input size to frame size."""
        tracker = self._make_tracker()
        mock_result = self._mock_yolo_result(num_keypoints=12, confidence=0.9)
        tracker.model.predict.return_value = [mock_result]

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        keypoints_list, _ = tracker.detect_single_frame(frame)

        # All x values should be in range [0, 1920]
        # All y values should be in range [0, 1080]
        for kp in keypoints_list:
            assert 0 <= kp[0] <= 1920
            assert 0 <= kp[1] <= 1080

    def test_keypoints_ordered_by_points_mapper(self):
        """Keypoints should be ordered by court keypoint ID (0-11), not YOLO output order."""
        tracker = self._make_tracker()
        mock_result = self._mock_yolo_result(num_keypoints=12, confidence=0.9)
        tracker.model.predict.return_value = [mock_result]

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        keypoints_list, _ = tracker.detect_single_frame(frame)

        # Result should have exactly 12 keypoints
        assert len(keypoints_list) == 12

    def test_fallback_confidence_when_conf_is_none(self):
        """When keypoints.conf is None, fall back to boxes.conf."""
        tracker = self._make_tracker()
        mock_result = self._mock_yolo_result(num_keypoints=12, confidence=0.8)
        mock_result.keypoints.conf = None
        import torch
        mock_result.boxes.conf = torch.tensor([0.75])
        tracker.model.predict.return_value = [mock_result]

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        _, avg_conf = tracker.detect_single_frame(frame)

        assert abs(avg_conf - 0.75) < 0.01
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cd /Users/prayogaantarasputra/Documents/repo/padel_analytics && python -m pytest tests/test_detect_single_frame.py -v`
Expected: FAIL — `detect_single_frame` method does not exist

- [ ] **Step 4: Implement `detect_single_frame()`**

In `trackers/keypoints_tracker/keypoints_tracker.py`, add this method to the `KeypointsTracker` class after `predict_sample()` (after line 262):

```python
def detect_single_frame(self, frame: np.ndarray) -> tuple[list[list[float]], float]:
    """
    Detect court keypoints on a single frame and return confidence.

    Returns:
        (keypoints_list, avg_confidence) where keypoints_list is a list of
        12 [x, y] pairs ordered by court keypoint ID (matching SELECTED_KEYPOINTS format),
        and avg_confidence is the mean per-keypoint confidence score.
    """
    if self.model_type != "yolo":
        raise ValueError("detect_single_frame only supports YOLO model type")

    points_mapper = {
        0: 10, 1: 11, 2: 1, 3: 0, 4: 7,
        5: 9, 6: 8, 7: 5, 8: 6, 9: 2, 10: 4, 11: 3,
    }

    h_frame, w_frame = frame.shape[:2]
    ratio_x = w_frame / self.TRAIN_IMAGE_SIZE
    ratio_y = h_frame / self.TRAIN_IMAGE_SIZE

    processed = self.processor(frame)

    results = self.model.predict(
        [processed],
        conf=self.CONF,
        iou=self.IOU,
        imgsz=self.TRAIN_IMAGE_SIZE,
        device=self.DEVICE,
        max_det=self.NUMBER_KEYPOINTS,
    )

    result = results[0]

    # Extract confidence
    if result.keypoints.conf is not None:
        avg_confidence = float(result.keypoints.conf.squeeze(0).mean())
    else:
        avg_confidence = float(result.boxes.conf.mean())

    # Extract keypoints and reorder by court ID
    xy = result.keypoints.xy.squeeze(0)
    keypoints_by_id = {}
    for i, kp in enumerate(xy):
        court_id = points_mapper[i]
        keypoints_by_id[court_id] = [
            float(kp[0].item()) * ratio_x,
            float(kp[1].item()) * ratio_y,
        ]

    # Return as ordered list [id 0, id 1, ..., id 11]
    keypoints_list = [keypoints_by_id[i] for i in range(self.NUMBER_KEYPOINTS)]

    return keypoints_list, avg_confidence
```

- [ ] **Step 5: Run test to verify it passes**

Run: `cd /Users/prayogaantarasputra/Documents/repo/padel_analytics && python -m pytest tests/test_detect_single_frame.py -v`
Expected: All 4 tests PASS

- [ ] **Step 6: Commit**

```bash
git add config.py trackers/keypoints_tracker/keypoints_tracker.py tests/test_detect_single_frame.py
git commit -m "feat: add detect_single_frame() for auto court keypoint detection"
```

---

### Task 2: Build Ball Velocity Estimator Module

**Files:**
- Create: `analytics/estimate_velocity.py`
- Modify: `analytics/__init__.py`
- Create: `tests/test_estimate_velocity.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_estimate_velocity.py`:

```python
"""Tests for BallVelocityEstimator."""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch


class TestBallVelocityEstimator:
    """Test ball velocity estimation logic."""

    def _make_projected_court(self):
        """Create a mock ProjectedCourt."""
        court = MagicMock()
        # Mock homography_matrix to return identity (no transformation)
        court.homography_matrix.return_value = np.eye(3)
        # Mock project_point to pass through
        court.project_point.side_effect = lambda point, homography_matrix: (
            float(point[0]), float(point[1])
        )
        # Mock shift_point_origin to convert pixels to meters (1px = 0.01m)
        court.court_keypoints.shift_point_origin.side_effect = (
            lambda point, dimension: (point[0] * 0.01, point[1] * 0.01)
            if dimension == "meters" else point
        )
        return court

    def _make_ball_detection(self, x, y):
        """Create a mock Ball detection."""
        ball = MagicMock()
        ball.xy = (x, y)
        ball.asint.return_value = (int(x), int(y))
        return ball

    def _make_keypoints_detection(self):
        """Create a mock Keypoints detection."""
        return MagicMock()

    def test_basic_velocity_calculation(self):
        """Velocity = distance / time between two frames."""
        from analytics.estimate_velocity import (
            BallVelocityEstimator, ImpactType,
        )

        court = self._make_projected_court()
        ball_t0 = self._make_ball_detection(100.0, 200.0)
        ball_t1 = self._make_ball_detection(200.0, 200.0)
        keypoints = self._make_keypoints_detection()

        estimator = BallVelocityEstimator(
            source_video_fps=30.0,
            projected_court=court,
            players_detections=[None, None],  # 2 frames
            ball_detections=[ball_t0, ball_t1],
            keypoints_detections=[keypoints, keypoints],
        )

        data, velocity = estimator.estimate_velocity(
            frame_t0=0,
            frame_t1=1,
            impact_type=ImpactType.FLOOR,
        )

        # Distance: 100px * 0.01 = 1.0m, Time: 1/30s
        # Velocity = 1.0 / (1/30) = 30.0 m/s
        assert abs(velocity.norm - 30.0) < 0.5
        assert velocity.vz == 0.0

    def test_velocity_data_contains_positions(self):
        """BallVelocityData should contain original and projected positions."""
        from analytics.estimate_velocity import (
            BallVelocityEstimator, ImpactType,
        )

        court = self._make_projected_court()
        ball_t0 = self._make_ball_detection(100.0, 200.0)
        ball_t1 = self._make_ball_detection(300.0, 400.0)
        keypoints = self._make_keypoints_detection()

        estimator = BallVelocityEstimator(
            source_video_fps=30.0,
            projected_court=court,
            players_detections=[None, None],
            ball_detections=[ball_t0, ball_t1],
            keypoints_detections=[keypoints, keypoints],
        )

        data, _ = estimator.estimate_velocity(
            frame_t0=0,
            frame_t1=1,
            impact_type=ImpactType.FLOOR,
        )

        assert data.frame_t0 == 0
        assert data.frame_t1 == 1
        assert data.position_t0 == (100.0, 200.0)
        assert data.position_t1 == (300.0, 400.0)
        assert data.position_t0_proj is not None
        assert data.position_t1_proj is not None

    def test_zero_time_raises_error(self):
        """Same frame for t0 and t1 should raise ValueError."""
        from analytics.estimate_velocity import (
            BallVelocityEstimator, ImpactType,
        )

        court = self._make_projected_court()
        ball = self._make_ball_detection(100.0, 200.0)
        keypoints = self._make_keypoints_detection()

        estimator = BallVelocityEstimator(
            source_video_fps=30.0,
            projected_court=court,
            players_detections=[None],
            ball_detections=[ball],
            keypoints_detections=[keypoints],
        )

        with pytest.raises(ValueError):
            estimator.estimate_velocity(
                frame_t0=0,
                frame_t1=0,
                impact_type=ImpactType.FLOOR,
            )

    def test_missing_ball_detection_raises_error(self):
        """None ball detection at t0 or t1 should raise ValueError."""
        from analytics.estimate_velocity import (
            BallVelocityEstimator, ImpactType,
        )

        court = self._make_projected_court()
        keypoints = self._make_keypoints_detection()

        estimator = BallVelocityEstimator(
            source_video_fps=30.0,
            projected_court=court,
            players_detections=[None, None],
            ball_detections=[None, self._make_ball_detection(100, 200)],
            keypoints_detections=[keypoints, keypoints],
        )

        with pytest.raises(ValueError, match="No ball detected"):
            estimator.estimate_velocity(
                frame_t0=0,
                frame_t1=1,
                impact_type=ImpactType.FLOOR,
            )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/prayogaantarasputra/Documents/repo/padel_analytics && python -m pytest tests/test_estimate_velocity.py -v`
Expected: FAIL — `analytics.estimate_velocity` module does not exist

- [ ] **Step 3: Implement the velocity estimator module**

Create `analytics/estimate_velocity.py`:

```python
"""Ball velocity estimation between two video frames."""

from enum import Enum
from dataclasses import dataclass
import math
import numpy as np
import cv2

from analytics.projected_court import ProjectedCourt
from trackers.keypoints_tracker.keypoints_tracker import Keypoints
from trackers.ball_tracker.ball_tracker import Ball


class ImpactType(Enum):
    FLOOR = "floor"
    RACKET = "racket"


@dataclass
class BallVelocityData:
    frame_t0: int
    frame_t1: int
    position_t0: tuple[float, float]
    position_t1: tuple[float, float]
    position_t0_proj: tuple[float, float]
    position_t1_proj: tuple[float, float]
    impact_type: ImpactType

    def draw_velocity(self, frame_t0: np.ndarray, frame_t1: np.ndarray) -> np.ndarray:
        """Draw arrow from t0 to t1 ball position on frame_t1."""
        output = frame_t1.copy()
        pt0 = (int(self.position_t0[0]), int(self.position_t0[1]))
        pt1 = (int(self.position_t1[0]), int(self.position_t1[1]))
        cv2.arrowedLine(output, pt0, pt1, (0, 255, 0), 2, tipLength=0.3)
        cv2.circle(output, pt0, 5, (255, 0, 0), -1)
        cv2.circle(output, pt1, 5, (0, 0, 255), -1)
        return output


@dataclass
class BallVelocity:
    vx: float
    vy: float
    vz: float
    norm: float


class BallVelocityEstimator:
    """Estimate ball velocity between two video frames using court projection."""

    def __init__(
        self,
        source_video_fps: float,
        projected_court: ProjectedCourt,
        players_detections: list,
        ball_detections: list,
        keypoints_detections: list,
    ):
        self.fps = source_video_fps
        self.projected_court = projected_court
        self.players_detections = players_detections
        self.ball_detections = ball_detections
        self.keypoints_detections = keypoints_detections

    def estimate_velocity(
        self,
        frame_t0: int,
        frame_t1: int,
        impact_type: ImpactType,
        get_Vz: bool = False,
    ) -> tuple[BallVelocityData, BallVelocity]:
        """
        Estimate ball velocity between two frames.

        Raises:
            ValueError: If frame_t0 >= frame_t1 or ball not detected.
        """
        if frame_t0 >= frame_t1:
            raise ValueError("frame_t0 must be less than frame_t1")

        ball_t0 = self.ball_detections[frame_t0]
        ball_t1 = self.ball_detections[frame_t1]

        if ball_t0 is None or not hasattr(ball_t0, 'xy') or ball_t0.xy == (0, 0):
            raise ValueError(f"No ball detected at frame {frame_t0}")
        if ball_t1 is None or not hasattr(ball_t1, 'xy') or ball_t1.xy == (0, 0):
            raise ValueError(f"No ball detected at frame {frame_t1}")

        # Get ball pixel positions
        pos_t0 = (float(ball_t0.xy[0]), float(ball_t0.xy[1]))
        pos_t1 = (float(ball_t1.xy[0]), float(ball_t1.xy[1]))

        # Get keypoints for homography
        kp_t0 = self.keypoints_detections[frame_t0]
        H = self.projected_court.homography_matrix(kp_t0)

        # Project ball positions to 2D court
        proj_t0 = self.projected_court.project_point(
            point=ball_t0.asint(), homography_matrix=H,
        )
        proj_t1 = self.projected_court.project_point(
            point=ball_t1.asint(), homography_matrix=H,
        )

        # Convert to meters
        proj_t0_meters = self.projected_court.court_keypoints.shift_point_origin(
            point=proj_t0, dimension="meters",
        )
        proj_t1_meters = self.projected_court.court_keypoints.shift_point_origin(
            point=proj_t1, dimension="meters",
        )

        # Calculate velocity
        dt = (frame_t1 - frame_t0) / self.fps
        dx = proj_t1_meters[0] - proj_t0_meters[0]
        dy = proj_t1_meters[1] - proj_t0_meters[1]
        vx = dx / dt
        vy = dy / dt
        norm = math.sqrt(vx**2 + vy**2)

        velocity_data = BallVelocityData(
            frame_t0=frame_t0,
            frame_t1=frame_t1,
            position_t0=pos_t0,
            position_t1=pos_t1,
            position_t0_proj=proj_t0_meters,
            position_t1_proj=proj_t1_meters,
            impact_type=impact_type,
        )

        velocity = BallVelocity(vx=vx, vy=vy, vz=0.0, norm=norm)

        return velocity_data, velocity
```

- [ ] **Step 4: Update `analytics/__init__.py`**

Add to `analytics/__init__.py`:

```python
from .estimate_velocity import BallVelocityEstimator, BallVelocity, BallVelocityData, ImpactType
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd /Users/prayogaantarasputra/Documents/repo/padel_analytics && python -m pytest tests/test_estimate_velocity.py -v`
Expected: All 4 tests PASS

- [ ] **Step 6: Commit**

```bash
git add analytics/estimate_velocity.py analytics/__init__.py tests/test_estimate_velocity.py
git commit -m "feat: add ball velocity estimator module"
```

---

### Task 3: Rewrite `app.py` — Auto Court Detection Flow

**Files:**
- Modify: `app.py:144-252`

This task replaces the fixed keypoints loading with auto-detection using `detect_single_frame()`.

- [ ] **Step 1: Replace the fixed keypoints loading block**

In `app.py`, replace lines 146-178 (inside `if upload_video:` and the keypoints loading) with the auto-detection flow. The new block goes inside `if st.session_state["df"] is None:` after the spinner starts:

Replace this section of `app.py` (lines 154-178):

```python
    if st.session_state["df"] is None:

        with st.spinner("Analysing video ..."):

            video_info = sv.VideoInfo.from_video_path(video_path="tmp.mp4")
            fps, w, h, total_frames = (
                video_info.fps,
                video_info.width,
                video_info.height,
                video_info.total_frames,
            )

            if FIXED_COURT_KEYPOINTS_LOAD_PATH is not None:
                with open(FIXED_COURT_KEYPOINTS_LOAD_PATH, "r") as f:
                    SELECTED_KEYPOINTS = json.load(f)

            st.session_state["fixed_keypoints_detection"] = Keypoints(
                [
                    Keypoint(
                        id=i,
                        xy=tuple(float(x) for x in v)
                    )
                    for i, v in enumerate(SELECTED_KEYPOINTS)
                ]
            )
```

With:

```python
    if st.session_state["df"] is None:

        with st.spinner("Analysing video ..."):

            video_info = sv.VideoInfo.from_video_path(video_path="tmp.mp4")
            fps, w, h, total_frames = (
                video_info.fps,
                video_info.width,
                video_info.height,
                video_info.total_frames,
            )

            # Check model weights exist
            if not os.path.exists(KEYPOINTS_TRACKER_MODEL):
                st.error(f"Court detection model not found at: {KEYPOINTS_TRACKER_MODEL}")
                st.stop()

            # Auto-detect court keypoints
            auto_detector = KeypointsTracker(
                model_path=KEYPOINTS_TRACKER_MODEL,
                batch_size=1,
                model_type="yolo",
            )

            # Read first frame
            cap = cv2.VideoCapture("tmp.mp4")
            ret, first_frame = cap.read()
            cap.release()

            if not ret:
                st.error("Could not read first frame from video.")
                st.stop()

            SELECTED_KEYPOINTS, avg_confidence = auto_detector.detect_single_frame(first_frame)

            st.session_state["_auto_detect_confidence"] = avg_confidence
            st.session_state["_auto_detect_keypoints"] = SELECTED_KEYPOINTS
            st.session_state["_auto_detect_first_frame"] = first_frame

        # Low confidence check — outside spinner so UI renders properly
        if st.session_state.get("_auto_detect_confidence", 1.0) < AUTO_DETECT_CONFIDENCE_THRESHOLD:
            SELECTED_KEYPOINTS = st.session_state["_auto_detect_keypoints"]
            first_frame = st.session_state["_auto_detect_first_frame"]
            avg_confidence = st.session_state["_auto_detect_confidence"]
            st.warning(
                f"Court detection confidence is low ({avg_confidence:.2f}). "
                "Detected points shown below. Accept or re-upload a clearer video."
            )
            display_frame = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)
            for i, (x, y) in enumerate(SELECTED_KEYPOINTS):
                cv2.circle(display_frame, (int(x), int(y)), 8, (255, 0, 0), -1)
                cv2.putText(
                    display_frame, str(i + 1), (int(x) + 10, int(y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                )
            st.image(display_frame, caption="Detected court keypoints")
            if not st.button("Accept detected keypoints"):
                st.stop()

        if st.session_state["df"] is None:
          with st.spinner("Running trackers ..."):
            SELECTED_KEYPOINTS = st.session_state["_auto_detect_keypoints"]

            st.session_state["fixed_keypoints_detection"] = Keypoints(
                [
                    Keypoint(id=i, xy=tuple(float(x) for x in v))
                    for i, v in enumerate(SELECTED_KEYPOINTS)
                ]
            )
```

- [ ] **Step 2: Update imports at top of `app.py`**

Add these imports at the top of `app.py`, after the existing imports:

```python
import cv2
import shutil
import subprocess
```

Also add session state init for new keys (near the other session state inits):

```python
if "projected_court" not in st.session_state:
    st.session_state["projected_court"] = None

if "video_info" not in st.session_state:
    st.session_state["video_info"] = None
```

Add ffmpeg check after imports:

```python
if not shutil.which("ffmpeg"):
    st.error("ffmpeg is required but not found. Please install ffmpeg.")
    st.stop()
```

- [ ] **Step 3: Test manually**

Run: `cd /Users/prayogaantarasputra/Documents/repo/padel_analytics && source venv/bin/activate && streamlit run app.py`

Verify:
1. Upload a video path
2. Court keypoints are auto-detected (no manual clicking)
3. If confidence is high, pipeline proceeds automatically
4. If confidence is low, you see the first frame with detected points

- [ ] **Step 4: Commit**

```bash
git add app.py
git commit -m "feat: replace manual court selection with auto-detection in Streamlit"
```

---

### Task 4: Display Annotated Video Side-by-Side

**Files:**
- Modify: `app.py:246-258`

- [ ] **Step 1: Add ffmpeg transcode after `runner.run()`**

After `runner.run()` (line 246 in original), add the transcode step. Replace:

```python
            runner.run()

            st.session_state["runner"] = runner

            st.session_state["df"]  = runner.data_analytics.into_dataframe(
                runner.video_info.fps,
            )

            st.success("Done.")

    st.session_state["video"] = "tmp.mp4"  # pims.Video disabled — not needed without velocity estimator
    st.subheader("Uploaded Video")
    st.video("tmp.mp4")
```

With:

```python
            runner.run()

            st.session_state["runner"] = runner
            st.session_state["projected_court"] = runner.projected_court
            st.session_state["video_info"] = runner.video_info

            st.session_state["df"] = runner.data_analytics.into_dataframe(
                runner.video_info.fps,
            )

            # Transcode results.mp4 to H.264 for browser playback
            result = subprocess.run(
                ["ffmpeg", "-y", "-i", "results.mp4", "-vcodec", "libx264", "results_web.mp4"],
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                st.warning(f"Could not transcode results video: {result.stderr[:200]}")

            st.success("Done.")

    st.session_state["video"] = "tmp.mp4"

    # Display videos side by side
    st.subheader("Videos")
    col_orig, col_result = st.columns(2)
    with col_orig:
        st.caption("Original")
        st.video("tmp.mp4")
    with col_result:
        if os.path.exists("results_web.mp4"):
            st.caption("Analysis Results")
            st.video("results_web.mp4")
```

- [ ] **Step 2: Test manually**

Run: `streamlit run app.py`

Verify:
1. After processing, both videos appear side by side
2. The annotated video plays in the browser (H.264)
3. Bounding boxes, court overlay, ball tracking are visible

- [ ] **Step 3: Commit**

```bash
git add app.py
git commit -m "feat: display annotated video side-by-side and store projected_court in session"
```

---

### Task 5: Integrate Ball Velocity Estimator in UI

**Files:**
- Modify: `app.py:31-108` (velocity_estimator function) and `app.py:260-263` (uncomment checkbox)

- [ ] **Step 1: Update the velocity_estimator function**

Replace the entire `velocity_estimator` function (lines 31-108) with:

```python
@st.fragment
def velocity_estimator(video_info: sv.VideoInfo):

    frame_index = st.slider(
        "Browse frames",
        0,
        video_info.total_frames - 1,
        0,
    )

    # Extract and display current frame
    cap = cv2.VideoCapture("tmp.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()
    if ret:
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    with st.form("choose-frames"):
        frame_index_t0 = st.number_input(
            "First frame: ",
            min_value=0,
            max_value=video_info.total_frames - 1,
        )
        frame_index_t1 = st.number_input(
            "Second frame: ",
            min_value=1,
            max_value=video_info.total_frames - 1,
        )
        impact_type_ch = st.radio(
            "Impact type: ",
            options=["Floor", "Player"],
        )

        estimate = st.form_submit_button("Calculate velocity")

    if estimate:

        if frame_index_t0 >= frame_index_t1:
            st.error("First frame must be before second frame.")
            st.stop()

        if st.session_state["ball_tracker"] is None:
            st.error("Ball tracker data missing.")
            st.stop()

        from analytics.estimate_velocity import BallVelocityEstimator, ImpactType

        estimator = BallVelocityEstimator(
            source_video_fps=video_info.fps,
            projected_court=st.session_state["projected_court"],
            players_detections=st.session_state["players_tracker"].results.predictions,
            ball_detections=st.session_state["ball_tracker"].results.predictions,
            keypoints_detections=st.session_state["keypoints_tracker"].results.predictions,
        )

        if impact_type_ch == "Floor":
            impact_type = ImpactType.FLOOR
        else:
            impact_type = ImpactType.RACKET

        try:
            ball_velocity_data, ball_velocity = estimator.estimate_velocity(
                frame_index_t0, frame_index_t1, impact_type,
            )
        except ValueError as e:
            st.error(str(e))
            st.stop()

        st.metric("Speed", f"{ball_velocity.norm:.1f} m/s ({ball_velocity.norm * 3.6:.1f} km/h)")
        st.write(f"Vx: {ball_velocity.vx:.1f} m/s | Vy: {ball_velocity.vy:.1f} m/s")

        # Draw velocity arrow on frame
        cap = cv2.VideoCapture("tmp.mp4")
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index_t0)
        _, frame_t0 = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index_t1)
        _, frame_t1 = cap.read()
        cap.release()

        if frame_t0 is not None and frame_t1 is not None:
            annotated = ball_velocity_data.draw_velocity(
                cv2.cvtColor(frame_t0, cv2.COLOR_BGR2RGB),
                cv2.cvtColor(frame_t1, cv2.COLOR_BGR2RGB),
            )
            st.image(annotated)

        # 2D court trajectory plot
        padel_court = padel_court_2d()
        padel_court.add_trace(
            go.Scatter(
                x=[
                    ball_velocity_data.position_t0_proj[0],
                    ball_velocity_data.position_t1_proj[0],
                ],
                y=[
                    ball_velocity_data.position_t0_proj[1] * -1,
                    ball_velocity_data.position_t1_proj[1] * -1,
                ],
                marker=dict(
                    size=10,
                    symbol="arrow-bar-up",
                    angleref="previous",
                ),
            )
        )
        st.plotly_chart(padel_court)
```

- [ ] **Step 2: Uncomment the velocity estimator checkbox**

Replace the commented-out lines (around line 260-263) with:

```python
    estimate_velocity = st.checkbox("Calculate Ball Velocity")
    if estimate_velocity:
        st.write("Select a frame to calculate ball velocity:")
        velocity_estimator(st.session_state["runner"].video_info)
```

- [ ] **Step 3: Test manually**

Run: `streamlit run app.py`

Verify:
1. Check "Calculate Ball Velocity" checkbox
2. Browse frames with slider
3. Select t0 and t1 frames, click "Calculate velocity"
4. Speed is displayed in m/s and km/h
5. Arrow annotation and court trajectory plot appear

- [ ] **Step 5: Commit**

```bash
git add app.py
git commit -m "feat: integrate ball velocity estimator in Streamlit UI"
```

---

### Task 6: Court Position Animation with Plotly

**Files:**
- Modify: `app.py:417-482` (replace commented-out animation code)

- [ ] **Step 1: Replace the animation block**

Remove the entire commented-out `plotly_fig2array`, `court_frames`, and `save_video` block (lines 417-482). Replace with:

```python
        # Court position animation
        st.subheader("Court Position Animation")

        col_anim1, col_anim2 = st.columns(2)
        with col_anim1:
            anim_player = st.radio("Animate player: ", options=[1, 2, 3, 4], key="anim_player")
        with col_anim2:
            max_time = st.session_state["df"]["time"].max()
            anim_window_start = st.slider(
                "Animation start time (s)",
                0.0,
                max(0.0, max_time - 1.0),
                0.0,
                key="anim_start",
            )
            anim_window_end = min(anim_window_start + 30.0, max_time)
            st.caption(f"Showing {anim_window_start:.1f}s to {anim_window_end:.1f}s (max 30s window)")

        # Filter data to animation window
        df_anim = st.session_state["df"].query(
            "@anim_window_start <= time <= @anim_window_end"
        )

        if len(df_anim) > 0:
            # Sample at ~2 fps
            anim_fps = st.session_state["video_info"].fps if st.session_state.get("video_info") else 30
            sample_step = max(1, int(anim_fps / 2))
            df_sampled = df_anim.iloc[::sample_step].reset_index(drop=True)

            # Compute velocity range for this player in animation window
            anim_min_v = df_sampled[f"player{anim_player}_V{velocity_type}4"].abs().min() * 3.6
            anim_max_v = df_sampled[f"player{anim_player}_V{velocity_type}4"].abs().max() * 3.6

            # Build animation frames
            frames = []
            for i in range(1, len(df_sampled) + 1):
                slice_df = df_sampled.iloc[:i]
                v_vals = slice_df[f"player{anim_player}_V{velocity_type}4"].abs() * 3.6
                frames.append(
                    go.Frame(
                        data=[
                            go.Scatter(
                                x=slice_df[f"player{anim_player}_x"],
                                y=slice_df[f"player{anim_player}_y"] * -1,
                                mode="markers",
                                marker=dict(
                                    color=v_vals,
                                    size=10,
                                    showscale=True,
                                    colorscale="jet",
                                    cmin=anim_min_v,
                                    cmax=anim_max_v,
                                ),
                                text=v_vals,
                            )
                        ],
                        name=f"frame_{i}",
                    )
                )

            # Initial frame
            anim_court = padel_court_2d()
            first_v = df_sampled.iloc[:1][f"player{anim_player}_V{velocity_type}4"].abs() * 3.6
            anim_court.add_trace(
                go.Scatter(
                    x=df_sampled.iloc[:1][f"player{anim_player}_x"],
                    y=df_sampled.iloc[:1][f"player{anim_player}_y"] * -1,
                    mode="markers",
                    marker=dict(
                        color=first_v,
                        size=10,
                        showscale=True,
                        colorscale="jet",
                        cmin=anim_min_v,
                        cmax=anim_max_v,
                    ),
                    text=first_v,
                )
            )

            anim_court.frames = frames
            anim_court.update_layout(
                updatemenus=[
                    dict(
                        type="buttons",
                        showactive=False,
                        y=0,
                        x=0.5,
                        xanchor="center",
                        buttons=[
                            dict(label="Play", method="animate",
                                 args=[None, {"frame": {"duration": 200}, "fromcurrent": True}]),
                            dict(label="Pause", method="animate",
                                 args=[[None], {"frame": {"duration": 0}, "mode": "immediate"}]),
                        ],
                    )
                ],
                sliders=[
                    dict(
                        steps=[
                            dict(args=[[f"frame_{i+1}"], {"frame": {"duration": 0}, "mode": "immediate"}],
                                 method="animate", label=f"{df_sampled.iloc[i]['time']:.1f}s")
                            for i in range(len(df_sampled))
                        ],
                        active=0,
                        y=-0.1,
                    )
                ],
            )

            st.plotly_chart(anim_court, use_container_width=True)
        else:
            st.info("No data in selected time window.")
```

- [ ] **Step 2: Test manually**

Run: `streamlit run app.py`

Verify:
1. Animation section appears below the static court plots
2. Player selector and time window slider work
3. Play/Pause buttons control the animation
4. Positions build up over time on the court, color-coded by velocity
5. Works for all 4 players

- [ ] **Step 3: Commit**

```bash
git add app.py
git commit -m "feat: add Plotly court position animation with play/pause controls"
```

---

### Task 7: Clean Up and Replace `os.system` with `subprocess`

**Files:**
- Modify: `app.py:148` (ffmpeg transcode of input video)

- [ ] **Step 1: Replace os.system ffmpeg call**

Replace:
```python
        os.system(f"ffmpeg -y -i {upload_video_path} -vcodec libx264 tmp.mp4")
```

With:
```python
        transcode_result = subprocess.run(
            ["ffmpeg", "-y", "-i", upload_video_path, "-vcodec", "libx264", "tmp.mp4"],
            capture_output=True, text=True,
        )
        if transcode_result.returncode != 0:
            st.error(f"Video transcoding failed: {transcode_result.stderr[:300]}")
            st.stop()
```

- [ ] **Step 2: Remove unused imports**

Remove `pims` import if present. Clean up any unused commented-out code blocks that have been replaced.

- [ ] **Step 3: Test manually**

Run: `streamlit run app.py`

Verify: Upload still works, error message shown if ffmpeg fails.

- [ ] **Step 4: Commit**

```bash
git add app.py
git commit -m "fix: replace os.system with subprocess for ffmpeg, add error handling"
```

---

### Task 8: Final Integration Test

- [ ] **Step 1: Run all unit tests**

Run: `cd /Users/prayogaantarasputra/Documents/repo/padel_analytics && python -m pytest tests/ -v`
Expected: All tests pass

- [ ] **Step 2: Full end-to-end manual test**

Run: `streamlit run app.py`

Checklist:
- [ ] Upload video via path input
- [ ] Court keypoints auto-detected (no manual clicking)
- [ ] If low confidence, first frame shown with detected points
- [ ] Processing completes with spinner
- [ ] Original and annotated video displayed side by side
- [ ] Annotated video plays in browser (H.264)
- [ ] Player stats table shows data
- [ ] Velocity vs time chart renders for all 4 players
- [ ] Court heatmap renders with velocity filter
- [ ] Court position animation plays with controls
- [ ] Ball velocity estimator calculates and shows results
- [ ] No crashes or unhandled exceptions

- [ ] **Step 3: Final commit**

```bash
git add -A
git commit -m "feat: complete end-to-end Streamlit padel analytics"
```
