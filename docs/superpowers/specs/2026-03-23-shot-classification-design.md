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
- **Player positions** — bounding boxes + `.projection` (pixel coords on mini-court canvas). To get meters, must call `projected_court.court_keypoints.shift_point_origin(projection, "meters")`
- **Player pose keypoints** — 13 joints: `left_foot`, `right_foot`, `torso`, `right_shoulder`, `left_shoulder`, `head`, `neck`, `left_hand`, `right_hand`, `right_knee`, `left_knee`, `right_elbow`, `left_elbow` (pixel coordinates in video frame). **Note:** Keypoints are returned per-skeleton without player IDs — must be matched to players by proximity (see Player-Keypoints Association below)
- **Ball position** — `xy` pixel coordinates in video frame, `visibility` flag (0 or 1), `.projection` (pixel coords on mini-court). Same meter conversion needed via `shift_point_origin()`
- **Court keypoints** — 12 keypoints for homography transformation

### Player-Keypoints Association

The `PlayerTracker` produces `Players` with tracked IDs (ByteTrack), while `PlayerKeypointsTracker` produces `PlayersKeypoints` — unordered skeletons without player IDs. To associate them:

- For each frame, compute the torso position of each skeleton and the center-bottom (feet) of each player bounding box
- Match skeletons to players by minimum Euclidean distance between torso and bounding box center-bottom
- Use Hungarian algorithm or greedy nearest-neighbor matching (greedy is sufficient for 4 players)
- Cache the association per frame in the `ShotEvent.player_keypoints_window`

## Pass 1: Impact Event Detection

### Signals

**Ball trajectory change:**
- Compute ball velocity direction per frame: `v_dir = (ball[f].xy - ball[f-1].xy)`
- Detect direction change >90 degrees between consecutive velocity vectors using dot product: `v_dir[f] . v_dir[f-1] < 0`
- Filter out floor bounces: require a player to be within a distance threshold of the ball position at the impact frame
- Distance threshold: compute player and ball positions in meters by projecting through homography then calling `shift_point_origin(point, "meters")`. Player feet within 2.0m of ball position. **Note:** `ImpactDetector` must compute these projections independently since `.projection` attributes are only set during `draw_and_collect_data()`, which runs after impact detection.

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
    ball_pixel_dy: float         # ball Y displacement in pixels after impact (negative = ball going UP in frame)
    ball_court_speed: float      # ball speed on 2D court plane (m/s, approximate for airborne balls)
    player_court_zone: str       # "net" (front half) or "baseline" (back half)
```

**Feature extraction details:**
- `hand_above_head`: Compare hitting hand Y coordinate with head Y coordinate across the window. In image coordinates, "above" means lower Y value. Count frames where `hand_y < head_y` — if 3+ frames, hand was above head.
- `hand_above_shoulder`: Same logic with shoulder Y of the hitting arm side.
- `ball_pixel_dy`: Use **pixel-space** ball Y-displacement as a proxy for vertical arc. From a fixed camera, a ball rising in 3D moves upward in the frame (Y decreases). Compute: `ball[f+3].xy[1] - ball[f].xy[1]` averaged over 3 frames after impact. Negative = ball going up (lob), positive = ball going down (smash). **Known limitation:** This is a 2D proxy for 3D movement. It works well from fixed elevated cameras typical in padel, but accuracy degrades with extreme camera angles. Not used for volley/drive classification.
- `ball_court_speed`: Euclidean distance between projected ball positions (converted to meters via `shift_point_origin()`) at impact frame and impact+2, divided by time. **Note:** This is the 2D court-plane speed. For airborne balls (smash, lob), the actual 3D speed is higher. Acceptable for relative comparisons (smash faster than lob).
- `player_court_zone`: Player projected Y position in meters (via `shift_point_origin()`). Net zone = front half of court (`|player_y| < 5.0m`). Baseline = back half (`|player_y| >= 5.0m`).

### Classification Rules

Applied in order — first match wins. Rules primarily use arm position (reliable from pose data) with ball signals as secondary confirmation:

1. **Smash**: `hand_above_head == True` AND `ball_pixel_dy > 0` (ball going down in frame) AND `ball_court_speed > 12 m/s`
2. **Lob**: `ball_pixel_dy < -PIXEL_DY_THRESHOLD` (ball going up significantly in frame) AND `ball_court_speed < 12 m/s`
3. **Bandeja/Vibora**: `hand_above_shoulder == True` AND not classified as Smash (hand above head but ball not steep down, or lower speed)
4. **Volley**: `player_court_zone == "net"` AND `hand_above_shoulder == False`
5. **Drive**: `player_court_zone == "baseline"` AND `hand_above_shoulder == False` AND `ball_court_speed > 8 m/s`
6. **Unknown**: fallback

**Note on thresholds:** `PIXEL_DY_THRESHOLD`, speed thresholds (12 m/s, 8 m/s), and frame counts are initial values that need tuning on real video data. They should be defined as class constants on `ShotClassifier` for easy adjustment. The pixel threshold depends on video resolution — normalize by frame height (e.g., `PIXEL_DY_THRESHOLD = frame_height * 0.02`).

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
                 projected_court, fps, frame_height): ...

    def _project_to_meters(self, point, keypoints_detection) -> tuple[float, float]:
        """Compute homography and project a point to court meters independently."""
        ...

    def _match_player_to_keypoints(self, player, player_keypoints_list) -> PlayerKeypoints:
        """Match a Player to its skeleton by torso-to-feet proximity."""
        ...

    def detect(self) -> list[ShotEvent]: ...

class ShotClassifier:
    """Pass 2: Classify each ShotEvent into a shot type."""

    SMASH_MIN_SPEED = 15.0  # m/s
    LOB_MAX_SPEED = 15.0  # m/s
    DRIVE_MIN_SPEED = 10.0  # m/s
    PIXEL_DY_RATIO = 0.02  # ball_pixel_dy threshold as fraction of frame height
    NET_ZONE_THRESHOLD = 5.0  # meters from center

    def classify(self, events: list[ShotEvent]) -> list[tuple[ShotEvent, ShotType]]: ...
    def _extract_features(self, event: ShotEvent) -> ShotFeatures: ...
```

### Modified files

- `trackers/runner.py` — After all trackers run and before `draw_and_collect_data()`, run `ImpactDetector.detect()` then `ShotClassifier.classify()`. `ImpactDetector` computes its own projections via `projected_court.homography_matrix()` and `projected_court.project_point()` + `shift_point_origin()` since `.projection` attributes are only set during `draw_and_collect_data()`. Pass classified shots to `draw_and_collect_data()` for video annotation.
- `analytics/projected_court.py` — Add shot label drawing method `draw_shot_label(frame, player_position, shot_type, alpha)`
- `app.py` — Add shot classification stats table, timeline chart, and shot events DataFrame to session state. Note: player keypoints tracker is stored as `st.session_state["player_keypoints_tracker"]` (singular "player").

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
