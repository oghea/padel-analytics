# Shot Classification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Detect ball impact events and classify each shot (Smash, Lob, Bandeja/Vibora, Volley, Drive) using rule-based analysis of pose keypoints, ball trajectory, and court position.

**Architecture:** Two-pass pipeline: Pass 1 detects impact events via ball trajectory reversal + arm motion peaks. Pass 2 classifies each event using hand position, ball pixel-Y displacement, court speed, and court zone. Results are annotated on video + displayed in Streamlit dashboard.

**Tech Stack:** Python 3.12, NumPy, OpenCV, Plotly, Streamlit

**Spec:** `docs/superpowers/specs/2026-03-23-shot-classification-design.md`

---

## File Structure

| Action | File | Responsibility |
|--------|------|----------------|
| Create | `analytics/shot_classifier.py` | ShotType enum, ShotEvent/ShotFeatures dataclasses, ImpactDetector, ShotClassifier |
| Modify | `trackers/runner.py` | Run shot classification after trackers, pass results to draw_and_collect_data |
| Modify | `analytics/projected_court.py` | Add draw_shot_label method |
| Modify | `app.py` | Add stats table, timeline chart, shot events DataFrame |
| Create | `tests/test_impact_detector.py` | Unit tests for impact detection |
| Create | `tests/test_shot_classifier.py` | Unit tests for shot classification rules |

---

### Task 1: ShotType Enum, ShotEvent, ShotFeatures Dataclasses

**Files:**
- Create: `analytics/shot_classifier.py`

- [ ] **Step 1: Create the module with data structures**

Create `analytics/shot_classifier.py`:

```python
"""Shot classification for padel analytics.

Two-pass pipeline:
  Pass 1 (ImpactDetector): detect ball impact events
  Pass 2 (ShotClassifier): classify each event into a shot type
"""

from enum import Enum
from dataclasses import dataclass, field
import math
import numpy as np


class ShotType(Enum):
    SMASH = "Smash"
    LOB = "Lob"
    BANDEJA_VIBORA = "Bandeja/Vibora"
    VOLLEY = "Volley"
    DRIVE = "Drive"
    UNKNOWN = "Unknown"


@dataclass
class ShotEvent:
    frame: int
    player_id: int
    ball_position: tuple[float, float]
    ball_position_proj_meters: tuple[float, float]
    player_position_proj_meters: tuple[float, float]
    player_keypoints_window: list  # list of PlayerKeypoints for [f-5, f+5]
    ball_positions_window: list  # list of (x, y) pixel tuples for [f-5, f+5]
    ball_meters_window: list  # list of (x, y) meter tuples for [f-5, f+5]
    hitting_hand: str  # "left" or "right"


@dataclass
class ShotFeatures:
    hand_above_head: bool
    hand_above_shoulder: bool
    ball_pixel_dy: float  # negative = ball going up in frame
    ball_court_speed: float  # m/s on court plane
    player_court_zone: str  # "net" or "baseline"
```

- [ ] **Step 2: Commit**

```bash
git add analytics/shot_classifier.py
git commit -m "feat: add ShotType, ShotEvent, ShotFeatures data structures"
```

---

### Task 2: ImpactDetector — Tests

**Files:**
- Create: `tests/test_impact_detector.py`

- [ ] **Step 1: Write tests**

Create `tests/test_impact_detector.py`:

```python
"""Tests for ImpactDetector."""

import numpy as np
import pytest
from unittest.mock import MagicMock


class TestImpactDetector:
    """Test ball impact event detection."""

    def _make_ball(self, x, y, visibility=1):
        ball = MagicMock()
        ball.xy = (x, y)
        ball.visibility = visibility
        ball.asint.return_value = (int(x), int(y))
        return ball

    def _make_player(self, player_id, feet_x, feet_y):
        player = MagicMock()
        player.id = player_id
        player.feet = (feet_x, feet_y)
        return player

    def _make_players(self, player_list):
        players = MagicMock()
        players.players = player_list
        players.__iter__ = lambda self: iter(player_list)
        return players

    def _make_player_keypoints(self, left_hand_xy, right_hand_xy, torso_xy,
                                head_xy, left_shoulder_xy, right_shoulder_xy):
        """Create a mock PlayerKeypoints with named keypoint access."""
        pk = MagicMock()
        keypoints = {
            "left_hand": MagicMock(xy=left_hand_xy),
            "right_hand": MagicMock(xy=right_hand_xy),
            "torso": MagicMock(xy=torso_xy),
            "head": MagicMock(xy=head_xy),
            "left_shoulder": MagicMock(xy=left_shoulder_xy),
            "right_shoulder": MagicMock(xy=right_shoulder_xy),
        }
        pk.__getitem__ = lambda self, name: keypoints[name]
        pk.keypoints_by_name = keypoints
        pk.player_keypoints = list(keypoints.values())
        return pk

    def _make_players_keypoints(self, keypoints_list):
        pks = MagicMock()
        pks.players_keypoints = keypoints_list
        return pks

    def _make_court(self):
        court = MagicMock()
        court.homography_matrix.return_value = np.eye(3)
        court.project_point.side_effect = lambda point, homography_matrix: (
            float(point[0]), float(point[1])
        )
        court.court_keypoints.shift_point_origin.side_effect = (
            lambda point, dimension: (point[0] * 0.01, point[1] * 0.01)
            if dimension == "meters" else point
        )
        return court

    def _make_keypoints_detection(self):
        return MagicMock()

    def test_detects_impact_on_ball_direction_change(self):
        """Impact detected when ball reverses direction near a player."""
        from analytics.shot_classifier import ImpactDetector

        # Ball moves right for 5 frames, then reverses left for 5 frames
        balls = []
        for i in range(5):
            balls.append(self._make_ball(100 + i * 10, 500))
        for i in range(5):
            balls.append(self._make_ball(140 - i * 10, 500))

        # Player near the ball at frame 4-5 (reversal point)
        player = self._make_player(1, 140, 500)
        players_list = [self._make_players([player]) for _ in range(10)]

        # Keypoints with arm motion (hand moves fast at frame 4-5)
        kp_list = []
        for i in range(10):
            hand_x = 130 + (20 if 3 <= i <= 6 else 0)
            pk = self._make_player_keypoints(
                left_hand_xy=(hand_x, 400 - (50 if 3 <= i <= 6 else 0)),
                right_hand_xy=(hand_x + 20, 400),
                torso_xy=(140, 500),
                head_xy=(140, 350),
                left_shoulder_xy=(130, 420),
                right_shoulder_xy=(150, 420),
            )
            kp_list.append(self._make_players_keypoints([pk]))

        court = self._make_court()
        court_kps = [self._make_keypoints_detection() for _ in range(10)]

        detector = ImpactDetector(
            ball_detections=balls,
            players_detections=players_list,
            player_keypoints_detections=kp_list,
            keypoints_detections=court_kps,
            projected_court=court,
            fps=30.0,
            frame_height=1080,
        )

        events = detector.detect()
        assert len(events) >= 1
        assert events[0].player_id == 1
        # Impact should be around frame 4-5 (direction change)
        assert 3 <= events[0].frame <= 6

    def test_skips_invisible_ball(self):
        """No impact detected when ball visibility is 0."""
        from analytics.shot_classifier import ImpactDetector

        balls = []
        for i in range(5):
            balls.append(self._make_ball(100 + i * 10, 500))
        for i in range(5):
            b = self._make_ball(140 - i * 10, 500, visibility=0)
            balls.append(b)

        player = self._make_player(1, 140, 500)
        players_list = [self._make_players([player]) for _ in range(10)]

        pk = self._make_player_keypoints(
            left_hand_xy=(130, 400), right_hand_xy=(150, 400),
            torso_xy=(140, 500), head_xy=(140, 350),
            left_shoulder_xy=(130, 420), right_shoulder_xy=(150, 420),
        )
        kp_list = [self._make_players_keypoints([pk]) for _ in range(10)]
        court = self._make_court()
        court_kps = [self._make_keypoints_detection() for _ in range(10)]

        detector = ImpactDetector(
            ball_detections=balls,
            players_detections=players_list,
            player_keypoints_detections=kp_list,
            keypoints_detections=court_kps,
            projected_court=court,
            fps=30.0,
            frame_height=1080,
        )

        events = detector.detect()
        assert len(events) == 0

    def test_no_impact_when_no_player_nearby(self):
        """No impact when ball reverses but no player is close."""
        from analytics.shot_classifier import ImpactDetector

        balls = []
        for i in range(5):
            balls.append(self._make_ball(100 + i * 10, 500))
        for i in range(5):
            balls.append(self._make_ball(140 - i * 10, 500))

        # Player far from ball
        player = self._make_player(1, 900, 900)
        players_list = [self._make_players([player]) for _ in range(10)]

        pk = self._make_player_keypoints(
            left_hand_xy=(900, 800), right_hand_xy=(920, 800),
            torso_xy=(900, 900), head_xy=(900, 750),
            left_shoulder_xy=(890, 820), right_shoulder_xy=(910, 820),
        )
        kp_list = [self._make_players_keypoints([pk]) for _ in range(10)]
        court = self._make_court()
        court_kps = [self._make_keypoints_detection() for _ in range(10)]

        detector = ImpactDetector(
            ball_detections=balls,
            players_detections=players_list,
            player_keypoints_detections=kp_list,
            keypoints_detections=court_kps,
            projected_court=court,
            fps=30.0,
            frame_height=1080,
        )

        events = detector.detect()
        assert len(events) == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/prayogaantarasputra/Documents/repo/padel_analytics && python -m pytest tests/test_impact_detector.py -v`
Expected: FAIL — `ImpactDetector` not defined

- [ ] **Step 3: Commit**

```bash
git add tests/test_impact_detector.py
git commit -m "test: add ImpactDetector tests"
```

---

### Task 3: ImpactDetector — Implementation

**Files:**
- Modify: `analytics/shot_classifier.py`

- [ ] **Step 1: Implement ImpactDetector**

Add to `analytics/shot_classifier.py`:

```python
class ImpactDetector:
    """Pass 1: Detect ball impact events from tracker results."""

    DIRECTION_CHANGE_THRESHOLD = 0  # dot product < 0 means >90 degrees
    PLAYER_DISTANCE_THRESHOLD = 2.0  # meters
    ARM_CONFIRM_WINDOW = 3  # frames
    MIN_IMPACT_GAP = 5  # frames
    WINDOW_SIZE = 5  # frames before/after impact

    def __init__(
        self,
        ball_detections: list,
        players_detections: list,
        player_keypoints_detections: list,
        keypoints_detections: list,
        projected_court,
        fps: float,
        frame_height: int,
    ):
        self.balls = ball_detections
        self.players = players_detections
        self.player_kps = player_keypoints_detections
        self.court_kps = keypoints_detections
        self.court = projected_court
        self.fps = fps
        self.frame_height = frame_height
        self.total_frames = len(ball_detections)

    def _project_to_meters(self, point, keypoints_detection):
        """Project a pixel point to court meters."""
        H = self.court.homography_matrix(keypoints_detection)
        proj = self.court.project_point(point=point, homography_matrix=H)
        return self.court.court_keypoints.shift_point_origin(
            point=proj, dimension="meters"
        )

    def _match_player_to_keypoints(self, player, players_keypoints_frame):
        """Match a Player to its skeleton by torso proximity to feet."""
        if not players_keypoints_frame or not players_keypoints_frame.players_keypoints:
            return None

        best_dist = float("inf")
        best_kp = None
        feet = player.feet

        for pk in players_keypoints_frame.players_keypoints:
            if not pk.keypoints_by_name or "torso" not in pk.keypoints_by_name:
                continue
            torso = pk["torso"].xy
            dist = math.sqrt((feet[0] - torso[0])**2 + (feet[1] - torso[1])**2)
            if dist < best_dist:
                best_dist = dist
                best_kp = pk

        return best_kp

    def _ball_direction_changes(self):
        """Find frames where ball trajectory reverses >90 degrees."""
        changes = []
        for f in range(2, self.total_frames):
            b0, b1, b2 = self.balls[f-2], self.balls[f-1], self.balls[f]
            if (b0 is None or b1 is None or b2 is None or
                b0.visibility == 0 or b1.visibility == 0 or b2.visibility == 0):
                continue

            v1 = (b1.xy[0] - b0.xy[0], b1.xy[1] - b0.xy[1])
            v2 = (b2.xy[0] - b1.xy[0], b2.xy[1] - b1.xy[1])

            dot = v1[0] * v2[0] + v1[1] * v2[1]
            if dot < self.DIRECTION_CHANGE_THRESHOLD:
                changes.append(f - 1)  # impact at the middle frame

        return changes

    def _player_hand_velocity(self, player, frame):
        """Get max hand velocity for a specific player at a frame, matched by proximity."""
        if frame < 1 or frame >= len(self.player_kps):
            return 0.0, "right"

        curr_frame_kps = self.player_kps[frame]
        prev_frame_kps = self.player_kps[frame - 1]

        curr_pk = self._match_player_to_keypoints(player, curr_frame_kps)
        prev_pk = self._match_player_to_keypoints(player, prev_frame_kps)

        if curr_pk is None or prev_pk is None:
            return 0.0, "right"

        max_vel = 0.0
        hand_name = "right"
        for name in ("left_hand", "right_hand"):
            if (name not in curr_pk.keypoints_by_name or
                    name not in prev_pk.keypoints_by_name):
                continue
            curr_xy = curr_pk[name].xy
            prev_xy = prev_pk[name].xy
            vel = math.sqrt((curr_xy[0]-prev_xy[0])**2 + (curr_xy[1]-prev_xy[1])**2)
            if vel > max_vel:
                max_vel = vel
                hand_name = name.replace("_hand", "")

        return max_vel, hand_name

    def detect(self) -> list[ShotEvent]:
        """Detect impact events."""
        direction_changes = self._ball_direction_changes()
        events = []
        last_impact_frame = -self.MIN_IMPACT_GAP - 1

        for frame in direction_changes:
            if frame - last_impact_frame < self.MIN_IMPACT_GAP:
                continue

            ball = self.balls[frame]
            if ball is None or ball.visibility == 0:
                continue

            # Find nearest player in meters
            players_frame = self.players[frame]
            if players_frame is None:
                continue

            court_kp = self.court_kps[frame]
            ball_meters = self._project_to_meters(ball.asint(), court_kp)

            best_player = None
            best_dist = float("inf")
            for player in players_frame:
                player_meters = self._project_to_meters(player.feet, court_kp)
                dist = math.sqrt(
                    (ball_meters[0] - player_meters[0])**2 +
                    (ball_meters[1] - player_meters[1])**2
                )
                if dist < best_dist:
                    best_dist = dist
                    best_player = player
                    best_player_meters = player_meters

            if best_dist > self.PLAYER_DISTANCE_THRESHOLD or best_player is None:
                continue

            # Confirm arm motion of the matched player near impact
            arm_confirmed = False
            hitting_hand = "right"
            for f_offset in range(-self.ARM_CONFIRM_WINDOW, self.ARM_CONFIRM_WINDOW + 1):
                f = frame + f_offset
                if f < 0 or f >= self.total_frames:
                    continue
                vel, hand = self._player_hand_velocity(best_player, f)
                if vel > 5.0:  # minimum pixel velocity threshold
                    arm_confirmed = True
                    hitting_hand = hand
                    break

            if not arm_confirmed:
                continue

            # Build keypoints window
            w = self.WINDOW_SIZE
            start = max(0, frame - w)
            end = min(self.total_frames, frame + w + 1)

            kp_window = []
            for f in range(start, end):
                pk = self._match_player_to_keypoints(
                    best_player, self.player_kps[f] if f < len(self.player_kps) else None
                )
                kp_window.append(pk)

            ball_window = []
            ball_meters_win = []
            for f in range(start, end):
                b = self.balls[f]
                if b is not None and b.visibility == 1:
                    ball_window.append(b.xy)
                    ball_meters_win.append(
                        self._project_to_meters(b.asint(), self.court_kps[f])
                    )
                else:
                    ball_window.append(None)
                    ball_meters_win.append(None)

            events.append(ShotEvent(
                frame=frame,
                player_id=best_player.id if best_player.id else 0,
                ball_position=ball.xy,
                ball_position_proj_meters=ball_meters,
                player_position_proj_meters=best_player_meters,
                player_keypoints_window=kp_window,
                ball_positions_window=ball_window,
                ball_meters_window=ball_meters_win,
                hitting_hand=hitting_hand,
            ))

            last_impact_frame = frame

        return events
```

- [ ] **Step 2: Run tests**

Run: `cd /Users/prayogaantarasputra/Documents/repo/padel_analytics && python -m pytest tests/test_impact_detector.py -v`
Expected: All 3 tests PASS

- [ ] **Step 3: Commit**

```bash
git add analytics/shot_classifier.py
git commit -m "feat: implement ImpactDetector for ball impact event detection"
```

---

### Task 4: ShotClassifier — Tests

**Files:**
- Create: `tests/test_shot_classifier.py`

- [ ] **Step 1: Write tests**

Create `tests/test_shot_classifier.py`:

```python
"""Tests for ShotClassifier."""

import pytest
from unittest.mock import MagicMock
from analytics.shot_classifier import (
    ShotClassifier, ShotEvent, ShotType,
)


class TestShotClassifier:
    """Test shot type classification rules."""

    def _make_event(self, hand_positions, head_y, shoulder_y,
                     ball_positions, player_y, hitting_hand="right"):
        """Create a ShotEvent with controlled keypoints and ball data."""
        kp_window = []
        for hand_xy in hand_positions:
            pk = MagicMock()
            pk.keypoints_by_name = {
                f"{hitting_hand}_hand": MagicMock(xy=hand_xy),
                "head": MagicMock(xy=(500, head_y)),
                f"{hitting_hand}_shoulder": MagicMock(xy=(500, shoulder_y)),
            }
            pk.__getitem__ = lambda self, name, kbn=pk.keypoints_by_name: kbn[name]
            kp_window.append(pk)

        return ShotEvent(
            frame=50,
            player_id=1,
            ball_position=(500.0, 500.0),
            ball_position_proj_meters=(0.0, player_y),
            player_position_proj_meters=(0.0, player_y),
            player_keypoints_window=kp_window,
            ball_positions_window=ball_positions,
            hitting_hand=hitting_hand,
        )

    def test_smash_classification(self):
        """Smash: hand above head, ball going down, high speed."""
        # Hand well above head (Y=200 vs head Y=350)
        hand_positions = [(500, 200)] * 10
        # Ball going DOWN in frame (positive dy)
        ball_positions = [(500, 400)] * 5 + [(500, 500), (500, 520), (500, 540), (500, 560), (500, 580)]
        event = self._make_event(
            hand_positions, head_y=350, shoulder_y=400,
            ball_positions=ball_positions, player_y=-7.0  # baseline
        )
        classifier = ShotClassifier(fps=30.0, frame_height=1080)
        results = classifier.classify([event])
        assert results[0][1] == ShotType.SMASH

    def test_lob_classification(self):
        """Lob: ball going up, low speed."""
        hand_positions = [(500, 450)] * 10  # hand below shoulder
        # Ball going UP in frame (negative dy)
        ball_positions = [(500, 500)] * 5 + [(500, 480), (500, 460), (500, 440), (500, 420), (500, 400)]
        event = self._make_event(
            hand_positions, head_y=350, shoulder_y=400,
            ball_positions=ball_positions, player_y=-7.0
        )
        classifier = ShotClassifier(fps=30.0, frame_height=1080)
        results = classifier.classify([event])
        assert results[0][1] == ShotType.LOB

    def test_bandeja_vibora_classification(self):
        """Bandeja/Vibora: hand above shoulder but not above head, flat ball."""
        # Hand between shoulder and head (Y=380 vs shoulder=400, head=350)
        hand_positions = [(500, 380)] * 10
        # Ball flat (small dy)
        ball_positions = [(500, 500)] * 5 + [(510, 502), (520, 504), (530, 503), (540, 505), (550, 504)]
        event = self._make_event(
            hand_positions, head_y=350, shoulder_y=400,
            ball_positions=ball_positions, player_y=-3.0  # net zone
        )
        classifier = ShotClassifier(fps=30.0, frame_height=1080)
        results = classifier.classify([event])
        assert results[0][1] == ShotType.BANDEJA_VIBORA

    def test_volley_classification(self):
        """Volley: near net, hand below shoulder."""
        hand_positions = [(500, 450)] * 10  # below shoulder
        ball_positions = [(500, 500)] * 5 + [(510, 502), (520, 504), (530, 503), (540, 505), (550, 504)]
        event = self._make_event(
            hand_positions, head_y=350, shoulder_y=400,
            ball_positions=ball_positions, player_y=-3.0  # net zone
        )
        classifier = ShotClassifier(fps=30.0, frame_height=1080)
        results = classifier.classify([event])
        assert results[0][1] == ShotType.VOLLEY

    def test_drive_classification(self):
        """Drive: baseline, hand below shoulder, fast ball."""
        hand_positions = [(500, 450)] * 10  # below shoulder
        # Ball moving fast horizontally
        ball_positions = [(500, 500)] * 5 + [(530, 502), (560, 504), (590, 503), (620, 505), (650, 504)]
        event = self._make_event(
            hand_positions, head_y=350, shoulder_y=400,
            ball_positions=ball_positions, player_y=-7.0  # baseline
        )
        classifier = ShotClassifier(fps=30.0, frame_height=1080)
        results = classifier.classify([event])
        assert results[0][1] == ShotType.DRIVE

    def test_unknown_fallback(self):
        """Unknown when no rule matches."""
        hand_positions = [(500, 450)] * 10
        # Slow ball, baseline, hand below shoulder — too slow for drive
        ball_positions = [(500, 500)] * 10
        event = self._make_event(
            hand_positions, head_y=350, shoulder_y=400,
            ball_positions=ball_positions, player_y=-7.0
        )
        classifier = ShotClassifier(fps=30.0, frame_height=1080)
        results = classifier.classify([event])
        assert results[0][1] == ShotType.UNKNOWN
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/prayogaantarasputra/Documents/repo/padel_analytics && python -m pytest tests/test_shot_classifier.py -v`
Expected: FAIL — `ShotClassifier` not defined

- [ ] **Step 3: Commit**

```bash
git add tests/test_shot_classifier.py
git commit -m "test: add ShotClassifier tests for all shot types"
```

---

### Task 5: ShotClassifier — Implementation

**Files:**
- Modify: `analytics/shot_classifier.py`

- [ ] **Step 1: Implement ShotClassifier**

Add to `analytics/shot_classifier.py`:

```python
class ShotClassifier:
    """Pass 2: Classify each ShotEvent into a shot type."""

    SMASH_MIN_SPEED = 12.0  # m/s
    LOB_MAX_SPEED = 12.0  # m/s
    DRIVE_MIN_SPEED = 8.0  # m/s
    PIXEL_DY_RATIO = 0.02  # ball_pixel_dy threshold as fraction of frame height
    NET_ZONE_THRESHOLD = 5.0  # meters from center
    HEAD_FRAME_COUNT = 3  # frames hand must be above head/shoulder

    def __init__(self, fps: float, frame_height: int):
        self.fps = fps
        self.frame_height = frame_height
        self.pixel_dy_threshold = frame_height * self.PIXEL_DY_RATIO

    def _extract_features(self, event: ShotEvent) -> ShotFeatures:
        """Extract classification features from a ShotEvent."""
        hand_key = f"{event.hitting_hand}_hand"
        shoulder_key = f"{event.hitting_hand}_shoulder"

        # Hand above head / shoulder
        above_head_count = 0
        above_shoulder_count = 0
        for pk in event.player_keypoints_window:
            if pk is None or not pk.keypoints_by_name:
                continue
            if hand_key not in pk.keypoints_by_name or "head" not in pk.keypoints_by_name:
                continue
            hand_y = pk[hand_key].xy[1]
            head_y = pk["head"].xy[1]
            if hand_y < head_y:
                above_head_count += 1
            if shoulder_key in pk.keypoints_by_name:
                shoulder_y = pk[shoulder_key].xy[1]
                if hand_y < shoulder_y:
                    above_shoulder_count += 1

        hand_above_head = above_head_count >= self.HEAD_FRAME_COUNT
        hand_above_shoulder = above_shoulder_count >= self.HEAD_FRAME_COUNT

        # Ball pixel dy (average over 3 frames after impact)
        ball_positions = event.ball_positions_window
        mid = len(ball_positions) // 2  # impact is in the middle
        ball_pixel_dy = 0.0
        dy_count = 0
        for i in range(mid, min(mid + 3, len(ball_positions) - 1)):
            if ball_positions[i] is not None and ball_positions[i + 1] is not None:
                ball_pixel_dy += ball_positions[i + 1][1] - ball_positions[i][1]
                dy_count += 1
        if dy_count > 0:
            ball_pixel_dy /= dy_count

        # Ball court speed from projected meter positions in the window
        ball_court_speed = 0.0
        ball_meters_window = event.ball_meters_window
        if mid + 2 < len(ball_meters_window) and ball_meters_window[mid] and ball_meters_window[mid + 2]:
            dx = ball_meters_window[mid + 2][0] - ball_meters_window[mid][0]
            dy = ball_meters_window[mid + 2][1] - ball_meters_window[mid][1]
            meter_dist = math.sqrt(dx**2 + dy**2)
            dt = 2.0 / self.fps
            ball_court_speed = meter_dist / dt if dt > 0 else 0.0

        # Player court zone
        player_y = abs(event.player_position_proj_meters[1])
        player_court_zone = "net" if player_y < self.NET_ZONE_THRESHOLD else "baseline"

        return ShotFeatures(
            hand_above_head=hand_above_head,
            hand_above_shoulder=hand_above_shoulder,
            ball_pixel_dy=ball_pixel_dy,
            ball_court_speed=ball_court_speed,
            player_court_zone=player_court_zone,
        )

    def classify(self, events: list[ShotEvent]) -> list[tuple[ShotEvent, ShotType]]:
        """Classify each ShotEvent into a shot type."""
        results = []
        for event in events:
            features = self._extract_features(event)
            shot_type = self._apply_rules(features)
            results.append((event, shot_type))
        return results

    def _apply_rules(self, f: ShotFeatures) -> ShotType:
        """Apply classification rules in order. First match wins."""
        # 1. Smash: hand above head + ball going down + fast
        if (f.hand_above_head and f.ball_pixel_dy > 0
                and f.ball_court_speed > self.SMASH_MIN_SPEED):
            return ShotType.SMASH

        # 2. Lob: ball going up significantly + slow
        if (f.ball_pixel_dy < -self.pixel_dy_threshold
                and f.ball_court_speed < self.LOB_MAX_SPEED):
            return ShotType.LOB

        # 3. Bandeja/Vibora: hand above shoulder (but not smash)
        if f.hand_above_shoulder:
            return ShotType.BANDEJA_VIBORA

        # 4. Volley: near net + hand below shoulder
        if f.player_court_zone == "net" and not f.hand_above_shoulder:
            return ShotType.VOLLEY

        # 5. Drive: baseline + fast
        if (f.player_court_zone == "baseline" and not f.hand_above_shoulder
                and f.ball_court_speed > self.DRIVE_MIN_SPEED):
            return ShotType.DRIVE

        # 6. Unknown
        return ShotType.UNKNOWN
```

- [ ] **Step 2: Run all tests**

Run: `cd /Users/prayogaantarasputra/Documents/repo/padel_analytics && python -m pytest tests/test_shot_classifier.py tests/test_impact_detector.py -v`
Expected: All tests PASS

- [ ] **Step 3: Commit**

```bash
git add analytics/shot_classifier.py
git commit -m "feat: implement ShotClassifier with rule-based shot type classification"
```

---

### Task 6: Integrate Shot Classification into Runner

**Files:**
- Modify: `trackers/runner.py`
- Modify: `analytics/projected_court.py`

- [ ] **Step 1: Add shot label drawing to projected_court.py**

Add method to `ProjectedCourt` class in `analytics/projected_court.py`, after `draw_projected_ball`:

```python
    SHOT_COLORS = {
        "Smash": (255, 0, 0),
        "Lob": (0, 255, 0),
        "Bandeja/Vibora": (255, 165, 0),
        "Volley": (0, 0, 255),
        "Drive": (255, 255, 0),
        "Unknown": (128, 128, 128),
    }

    def draw_shot_label(
        self,
        frame: np.ndarray,
        position: tuple[int, int],
        shot_type_name: str,
        player_id: int,
    ) -> np.ndarray:
        """Draw shot type label near a player."""
        color = self.SHOT_COLORS.get(shot_type_name, (128, 128, 128))
        label = f"P{player_id}: {shot_type_name}"
        x, y = position
        # Background rectangle
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x, y - th - 10), (x + tw + 10, y), color, -1)
        cv2.putText(frame, label, (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return frame
```

- [ ] **Step 2: Integrate into runner.py**

In `trackers/runner.py`, add import at the top (inside the class or deferred):

After `self.projected_court = ProjectedCourt(self.video_info)` in `__init__`, add:

```python
        self.shot_events = []  # populated after trackers run
```

In `run()`, after the tracker loop and before `self.draw_and_collect_data()`, add:

```python
        # Shot classification
        from analytics.shot_classifier import ImpactDetector, ShotClassifier
        from trackers.players_keypoints_tracker.players_keypoints_tracker import PlayersKeypoints

        # Get all tracker predictions
        players_preds = self.trackers.get("players_tracker")
        ball_preds = self.trackers.get("ball_tracker")
        kp_preds = self.trackers.get("keypoints_tracker")
        pkp_preds = self.trackers.get("players_keypoints_tracker")

        if all(t is not None for t in [players_preds, ball_preds, kp_preds, pkp_preds]):
            detector = ImpactDetector(
                ball_detections=ball_preds.results.predictions,
                players_detections=players_preds.results.predictions,
                player_keypoints_detections=pkp_preds.results.predictions,
                keypoints_detections=kp_preds.results.predictions,
                projected_court=self.projected_court,
                fps=self.video_info.fps,
                frame_height=self.video_info.height,
            )
            events = detector.detect()
            classifier = ShotClassifier(
                fps=self.video_info.fps,
                frame_height=self.video_info.height,
            )
            self.shot_events = classifier.classify(events)
            print(f"runner: Detected {len(self.shot_events)} shot events")
        else:
            self.shot_events = []
```

In `draw_and_collect_data()`, inside the frame loop after the projections are drawn (after `output_frame, self.data_analytics = ...`), add:

```python
            # Draw shot labels
            for event, shot_type in self.shot_events:
                if event.frame <= frame_index <= event.frame + 15:
                    # Find the player's position in this frame
                    if players_detection is not None:
                        for player in players_detection:
                            if player.id == event.player_id:
                                label_pos = (player.top_left[0], player.top_left[1] - 10)
                                output_frame = self.projected_court.draw_shot_label(
                                    output_frame, label_pos,
                                    shot_type.value, event.player_id,
                                )
                                break
```

- [ ] **Step 3: Run all tests**

Run: `cd /Users/prayogaantarasputra/Documents/repo/padel_analytics && python -m pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 4: Commit**

```bash
git add trackers/runner.py analytics/projected_court.py
git commit -m "feat: integrate shot classification into tracking pipeline with video labels"
```

---

### Task 7: Dashboard — Stats Table, Timeline Chart, Data Output

**Files:**
- Modify: `app.py`

- [ ] **Step 1: Add shot classification dashboard section**

In `app.py`, after the existing court position animation section and before the end of the `if st.session_state["df"] is not None:` block, add:

```python
        # Shot Classification
        if st.session_state.get("runner") and st.session_state["runner"].shot_events:
            st.header("Shot Classification")

            shot_events = st.session_state["runner"].shot_events
            video_fps = st.session_state["video_info"].fps

            def _compute_shot_speed_kmh(event, fps):
                """Compute ball speed in km/h from projected meter positions."""
                bm = event.ball_meters_window
                mid = len(bm) // 2
                if mid + 2 < len(bm) and bm[mid] and bm[mid + 2]:
                    dx = bm[mid+2][0] - bm[mid][0]
                    dy = bm[mid+2][1] - bm[mid][1]
                    dist = (dx**2 + dy**2) ** 0.5
                    dt = 2.0 / fps
                    return (dist / dt) * 3.6 if dt > 0 else 0.0
                return 0.0

            # Build shot events DataFrame
            shot_data = []
            for event, shot_type in shot_events:
                shot_data.append({
                    "frame": event.frame,
                    "time": event.frame / video_fps,
                    "player_id": event.player_id,
                    "shot_type": shot_type.value,
                    "ball_speed_kmh": _compute_shot_speed_kmh(event, video_fps),
                    "player_x": event.player_position_proj_meters[0],
                    "player_y": event.player_position_proj_meters[1],
                    "player_court_zone": "net" if abs(event.player_position_proj_meters[1]) < 5.0 else "baseline",
                })

            shot_df = pd.DataFrame(shot_data)
            st.session_state["shot_events_df"] = shot_df

            # Stats table
            st.subheader("Shot Distribution")
            if len(shot_df) > 0:
                pivot = shot_df.pivot_table(
                    index="player_id", columns="shot_type",
                    aggfunc="size", fill_value=0, margins=True,
                    margins_name="Total",
                )
                st.dataframe(pivot)

            # Timeline chart
            st.subheader("Shot Timeline")
            if len(shot_df) > 0:
                color_map = {
                    "Smash": "red", "Lob": "green", "Bandeja/Vibora": "orange",
                    "Volley": "blue", "Drive": "yellow", "Unknown": "gray",
                }
                fig_shots = go.Figure()
                for shot_type_name, color in color_map.items():
                    df_type = shot_df[shot_df["shot_type"] == shot_type_name]
                    if len(df_type) > 0:
                        fig_shots.add_trace(
                            go.Scatter(
                                x=df_type["time"],
                                y=df_type["player_id"],
                                mode="markers",
                                name=shot_type_name,
                                marker=dict(
                            color=color,
                            size=df_type["ball_speed_kmh"].clip(5, 30),
                        ),
                                text=df_type["shot_type"],
                                hovertemplate="Player %{y}<br>Time: %{x:.1f}s<br>%{text}<extra></extra>",
                            )
                        )
                fig_shots.update_layout(
                    xaxis_title="Time (s)",
                    yaxis_title="Player ID",
                    yaxis=dict(tickmode="linear", tick0=1, dtick=1),
                    height=300,
                )
                st.plotly_chart(fig_shots, use_container_width=True)
        else:
            st.info("No shot events detected.")
```

- [ ] **Step 2: Test manually**

Run: `streamlit run app.py`

Verify:
1. Shot Classification section appears after court animation
2. Stats table shows shot count per player per type
3. Timeline chart shows colored markers
4. Works with no shot events detected (shows info message)

- [ ] **Step 3: Commit**

```bash
git add app.py
git commit -m "feat: add shot classification stats table and timeline chart to dashboard"
```

---

### Task 8: Final Integration Test

- [ ] **Step 1: Run all unit tests**

Run: `cd /Users/prayogaantarasputra/Documents/repo/padel_analytics && python -m pytest tests/ -v`
Expected: All tests pass

- [ ] **Step 2: Verify app.py syntax**

Run: `python -c "import ast; ast.parse(open('app.py').read()); print('OK')"`
Expected: OK

- [ ] **Step 3: Final commit**

```bash
git add -A
git commit -m "feat: complete shot classification feature"
```
