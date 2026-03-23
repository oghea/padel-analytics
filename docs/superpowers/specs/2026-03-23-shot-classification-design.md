# Rule-Based Shot Classification for Padel Analytics

**Date:** 2026-03-23
**Approach:** Windowed Analysis (two-pass rule-based)

## Goal

Detect when each player hits the ball and classify the shot type (Smash, Lob, Bandeja/Vibora, Volley, Drive) using existing tracker data. Display results as video annotations, a stats table, and a timeline chart in the Streamlit dashboard.

## Shot Types

| Shot Type | Description |
|-----------|-------------|
| Smash | Overhead power shot, steep downward trajectory, high speed |
| Lob | High arc defensive shot, steep upward trajectory, low/medium speed |
| Bandeja/Vibora | Overhead control shots (combined), hand above shoulder, flat/slightly downward |
| Volley | Short shot near the net, hand below shoulder, flat trajectory |
| Drive | Flat/hard shot from baseline, hand below shoulder, high speed |
| Unknown | Fallback when no rule matches clearly |

## Available Data

From existing trackers, per frame:
- **Player positions** — bounding boxes + projected court positions (x, y in meters)
- **Player pose keypoints** — 13 joints: `left_foot`, `right_foot`, `torso`, `right_shoulder`, `left_shoulder`, `head`, `neck`, `left_hand`, `right_hand`, `right_knee`, `left_knee`, `right_elbow`, `left_elbow` (pixel coordinates)
- **Ball position** — `xy` pixel coordinates, `visibility` flag, projected court position
- **Court keypoints** — 12 keypoints for homography transformation

## Pass 1: Impact Event Detection

### Signals

**Ball trajectory change:**
- Compute ball velocity direction per frame: `v_dir = (ball[f].xy - ball[f-1].xy)`
- Detect direction change >90 degrees between consecutive velocity vectors using dot product: `v_dir[f] . v_dir[f-1] < 0`
- Filter out floor bounces: require a player to be within a distance threshold of the ball position at the impact frame
- Distance threshold: use projected court coordinates (meters) — player feet position within 2.0m of ball position

**Arm motion confirmation:**
- For each player, compute hand velocity per frame: `hand_vel = hand[f].xy - hand[f-1].xy`
- Use the faster-moving hand (max of left_hand, right_hand velocity magnitude)
- Detect velocity peak: hand speed at frame f is a local maximum and exceeds a minimum threshold
- Confirm impact: arm velocity peak within ±3 frames of ball trajectory change

### Combining Signals

An impact event is confirmed when:
1. Ball trajectory changes direction (>90 degrees)
2. A player is within 2.0m of the ball (projected court coordinates)
3. That player's arm velocity peaks within ±3 frames

**Conflict resolution:**
- If multiple players are near the ball: pick the one with the highest arm velocity at the impact frame
- If consecutive impacts are <5 frames apart: keep only the one with the strongest combined signal (largest direction change + highest arm velocity)
- If ball visibility is 0 at impact frame: skip the event

### Output

```python
@dataclass
class ShotEvent:
    frame: int                              # impact frame index
    player_id: int                          # 1-4, closest player who hit
    ball_position: tuple[float, float]      # ball xy pixels at impact
    ball_position_proj: tuple[float, float] # ball projected court position (meters)
    player_position_proj: tuple[float, float] # player projected court position (meters)
    player_keypoints_window: list           # pose keypoints for frames [f-5, f+5]
    ball_positions_window: list             # ball positions for frames [f-5, f+5]
    hitting_hand: str                       # "left" or "right" (whichever had higher velocity)
```

## Pass 2: Shot Classification Rules

For each `ShotEvent`, extract features from the 10-frame window (5 before, 5 after impact):

### Features

```python
@dataclass
class ShotFeatures:
    hand_above_head: bool        # hitting hand Y < head Y for 3+ frames in window
    hand_above_shoulder: bool    # hitting hand Y < shoulder Y for 3+ frames in window
    ball_trajectory_angle: float # angle of ball path after impact (degrees, 0=flat, +90=up, -90=down)
    ball_speed: float            # ball speed at impact (m/s, from projected positions)
    player_court_zone: str       # "net" (front half) or "baseline" (back half)
```

**Feature extraction details:**
- `hand_above_head`: Compare hitting hand Y coordinate with head Y coordinate across the window. In image coordinates, "above" means lower Y value. Count frames where `hand_y < head_y` — if 3+ frames, hand was above head.
- `hand_above_shoulder`: Same logic with shoulder Y of the hitting arm side.
- `ball_trajectory_angle`: Take ball positions in 5 frames after impact (projected to court meters). Compute the angle of the velocity vector: `atan2(dy, dx)` where dy is vertical court movement. Positive = moving toward opponent's side, the sign of the vertical component indicates up/down intent. Since we don't have 3D ball position, we approximate: if the ball's apparent size grows (pixel distance between frames decreases) after going up, it's arcing — but for simplicity, we use the court Y displacement rate. A lob travels slowly in court Y initially; a smash covers court Y distance fast with a steep angle.
- `ball_speed`: Euclidean distance between projected ball positions at impact frame and impact+2, divided by time.
- `player_court_zone`: Player projected Y position. Net zone = front half of court (|y| < 5m from net, i.e., |player_y| < 5.0). Baseline = back half (|player_y| >= 5.0).

### Classification Rules

Applied in order — first match wins:

1. **Smash**: `hand_above_head == True` AND `ball_trajectory_angle < -30` (steep downward) AND `ball_speed > 15 m/s`
2. **Lob**: `ball_trajectory_angle > 30` (steep upward) AND `ball_speed < 15 m/s`
3. **Bandeja/Vibora**: `hand_above_shoulder == True` AND `ball_trajectory_angle` between -30 and 30 (flat to slightly downward)
4. **Volley**: `player_court_zone == "net"` AND `hand_above_shoulder == False` AND `ball_trajectory_angle` between -30 and 30
5. **Drive**: `player_court_zone == "baseline"` AND `hand_above_shoulder == False` AND `ball_speed > 10 m/s`
6. **Unknown**: fallback

**Note on thresholds:** The angle and speed thresholds (30 degrees, 15 m/s, 10 m/s, etc.) are initial values that will likely need tuning based on real video data. They should be defined as constants in a config section for easy adjustment.

## Dashboard Integration

### Video Annotation
- In `draw_and_collect_data()`, when the current frame is within [impact_frame, impact_frame + 15], draw a label next to the hitting player
- Label format: "P{id}: {ShotType}" (e.g., "P1: Smash")
- Label color: white text on a semi-transparent colored background (different color per shot type)

### Stats Table
- New Streamlit section: "Shot Classification"
- Table with rows = players (1-4), columns = shot types, values = count
- Add totals row and column

### Timeline Chart
- Plotly scatter chart
- X-axis: time (seconds)
- Y-axis: player ID (1-4)
- Markers: color-coded by shot type, size proportional to ball speed
- Hover: shot type, speed (km/h), frame number

### Data Output
- Shot events stored in a separate DataFrame: `shot_events_df`
- Columns: `frame`, `time`, `player_id`, `shot_type`, `ball_speed_ms`, `ball_speed_kmh`, `player_x`, `player_y`, `player_court_zone`
- Accessible via `st.session_state["shot_events_df"]`

## Module Structure

### New file: `analytics/shot_classifier.py`

```python
class ShotType(Enum):
    SMASH = "Smash"
    LOB = "Lob"
    BANDEJA_VIBORA = "Bandeja/Vibora"
    VOLLEY = "Volley"
    DRIVE = "Drive"
    UNKNOWN = "Unknown"

@dataclass
class ShotEvent: ...

@dataclass
class ShotFeatures: ...

class ImpactDetector:
    """Pass 1: Detect ball impact events from tracker results."""

    DIRECTION_CHANGE_THRESHOLD = 0  # dot product < 0 means >90 degrees
    PLAYER_DISTANCE_THRESHOLD = 2.0  # meters
    ARM_CONFIRM_WINDOW = 3  # frames
    MIN_IMPACT_GAP = 5  # frames

    def __init__(self, ball_detections, players_detections,
                 player_keypoints_detections, keypoints_detections,
                 projected_court, fps): ...

    def detect(self) -> list[ShotEvent]: ...

class ShotClassifier:
    """Pass 2: Classify each ShotEvent into a shot type."""

    SMASH_MIN_SPEED = 15.0  # m/s
    LOB_MAX_SPEED = 15.0  # m/s
    DRIVE_MIN_SPEED = 10.0  # m/s
    STEEP_ANGLE = 30.0  # degrees
    NET_ZONE_THRESHOLD = 5.0  # meters from center

    def classify(self, events: list[ShotEvent]) -> list[tuple[ShotEvent, ShotType]]: ...
    def _extract_features(self, event: ShotEvent) -> ShotFeatures: ...
```

### Modified files

- `trackers/runner.py` — After all trackers run and before `draw_and_collect_data()`, run `ImpactDetector.detect()` then `ShotClassifier.classify()`. Pass classified shots to `draw_and_collect_data()` for video annotation.
- `analytics/projected_court.py` — Add shot label drawing method `draw_shot_label(frame, player_position, shot_type, alpha)`
- `app.py` — Add shot classification stats table, timeline chart, and shot events DataFrame to session state

## Error Handling

- If player keypoints tracker has no data for a frame: skip that frame in impact detection
- If ball is not visible for extended periods: don't detect impacts in those gaps
- If fewer than 5 frames before/after impact (start/end of video): use smaller window
- If no impacts detected: show "No shot events detected" in dashboard

## Testing Strategy

- Unit tests for `ImpactDetector` with mocked tracker data (known ball trajectory reversal + player positions)
- Unit tests for `ShotClassifier` with mocked `ShotEvent` data covering each shot type
- Unit tests for feature extraction (hand_above_head, ball_trajectory_angle, etc.)
- Integration test: run full pipeline on a test video clip
