"""Shot classification for padel analytics."""

from enum import Enum
from dataclasses import dataclass, field
import math
import numpy as np

__all__ = [
    "ShotType",
    "ShotEvent",
    "ShotFeatures",
    "ImpactDetector",
    "ShotClassifier",
    "DIRECTION_CHANGE_THRESHOLD",
    "PLAYER_DISTANCE_THRESHOLD",
    "ARM_CONFIRM_WINDOW",
    "MIN_IMPACT_GAP",
    "WINDOW_SIZE",
]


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
    player_keypoints_window: list
    ball_positions_window: list
    ball_meters_window: list
    hitting_hand: str


@dataclass
class ShotFeatures:
    hand_above_head: bool
    hand_above_shoulder: bool
    ball_pixel_dy: float
    ball_court_speed: float
    player_court_zone: str


# ---------------------------------------------------------------------------
# ImpactDetector
# ---------------------------------------------------------------------------

DIRECTION_CHANGE_THRESHOLD = 0
PLAYER_DISTANCE_THRESHOLD = 4.0  # metres (widened for projection inaccuracy)
ARM_CONFIRM_WINDOW = 3           # frames either side of the direction change
MIN_IMPACT_GAP = 5               # minimum frames between two impacts
WINDOW_SIZE = 5                  # context window for keypoints / ball data


class ImpactDetector:
    """
    Detects ball-racket impact events from tracking data.

    Parameters
    ----------
    ball_detections:
        Per-frame Ball objects (or None).
    players_detections:
        Per-frame Players objects (or None).
    player_keypoints_detections:
        Per-frame PlayersKeypoints objects (or None).
    keypoints_detections:
        Per-frame court Keypoints objects (or None).
    projected_court:
        ProjectedCourt instance used for homography / projection.
    fps:
        Video frames per second.
    frame_height:
        Video frame height in pixels.
    """

    def __init__(
        self,
        ball_detections,
        players_detections,
        player_keypoints_detections,
        keypoints_detections,
        projected_court,
        fps: float,
        frame_height: int,
    ):
        self.ball_detections = ball_detections
        self.players_detections = players_detections
        self.player_keypoints_detections = player_keypoints_detections
        self.keypoints_detections = keypoints_detections
        self.court = projected_court
        self.fps = fps
        self.frame_height = frame_height
        self.n_frames = len(ball_detections)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _project_to_meters(self, point, keypoints_detection) -> tuple[float, float]:
        """Project a pixel point to court-relative metres."""
        H = self.court.homography_matrix(keypoints_detection)
        projected = self.court.project_point(point, H)
        meters = self.court.court_keypoints.shift_point_origin(projected, "meters")
        return meters

    def _match_player_to_keypoints(self, player, players_keypoints_frame):
        """
        Return the PlayerKeypoints from *players_keypoints_frame* whose torso
        is closest (in pixels) to *player.feet*.

        Returns None if there are no skeletons in the frame.
        """
        if players_keypoints_frame is None:
            return None

        skeletons = players_keypoints_frame.players_keypoints
        if not skeletons:
            return None

        best_skeleton = None
        best_dist = float("inf")
        px, py = player.feet

        for skeleton in skeletons:
            kp_by_name = skeleton.keypoints_by_name
            if "torso" not in kp_by_name:
                continue
            torso = kp_by_name["torso"]
            tx, ty = torso.xy
            dist = math.sqrt((px - tx) ** 2 + (py - ty) ** 2)
            if dist < best_dist:
                best_dist = dist
                best_skeleton = skeleton

        return best_skeleton

    def _player_hand_velocity(self, player, frame: int) -> float:
        """
        Estimate the maximum hand speed (pixels/frame) for *player* at *frame*
        by comparing its matched skeleton at *frame* with its matched skeleton
        at *frame - 1*.

        Returns 0.0 when either frame has no usable data.
        """
        if frame < 1 or frame >= self.n_frames:
            return 0.0

        kp_curr = self.player_keypoints_detections[frame]
        kp_prev = self.player_keypoints_detections[frame - 1]

        skel_curr = self._match_player_to_keypoints(player, kp_curr)
        skel_prev = self._match_player_to_keypoints(player, kp_prev)

        if skel_curr is None or skel_prev is None:
            return 0.0

        max_vel = 0.0
        for hand_name in ("left_hand", "right_hand"):
            curr_kp_map = skel_curr.keypoints_by_name
            prev_kp_map = skel_prev.keypoints_by_name
            if hand_name not in curr_kp_map or hand_name not in prev_kp_map:
                continue
            cx, cy = curr_kp_map[hand_name].xy
            px2, py2 = prev_kp_map[hand_name].xy
            vel = math.sqrt((cx - px2) ** 2 + (cy - py2) ** 2)
            if vel > max_vel:
                max_vel = vel

        return max_vel

    def _ball_direction_changes(self) -> list[int]:
        """
        Return the list of frame indices where the ball reverses direction
        (dot-product of consecutive velocity vectors < DIRECTION_CHANGE_THRESHOLD).
        Only considers frames where the ball is visible.
        """
        changes = []
        for i in range(2, self.n_frames):
            b0 = self.ball_detections[i - 2]
            b1 = self.ball_detections[i - 1]
            b2 = self.ball_detections[i]

            if b0 is None or b1 is None or b2 is None:
                continue
            if getattr(b0, "visibility", 0) == 0:
                continue
            if getattr(b1, "visibility", 0) == 0:
                continue
            if getattr(b2, "visibility", 0) == 0:
                continue

            # velocity vectors
            vx1 = b1.xy[0] - b0.xy[0]
            vy1 = b1.xy[1] - b0.xy[1]
            vx2 = b2.xy[0] - b1.xy[0]
            vy2 = b2.xy[1] - b1.xy[1]

            dot = vx1 * vx2 + vy1 * vy2
            if dot < DIRECTION_CHANGE_THRESHOLD:
                # The reversal is centred on frame i-1 (the turning point)
                changes.append(i - 1)

        return changes

    def _dominant_hitting_hand(self, player, frame: int) -> str:
        """
        Return 'left', 'right', or 'unknown' based on which hand moved
        faster between frame-1 and frame for the given player.
        """
        if frame < 1 or frame >= self.n_frames:
            return "unknown"

        kp_curr = self.player_keypoints_detections[frame]
        kp_prev = self.player_keypoints_detections[frame - 1]

        skel_curr = self._match_player_to_keypoints(player, kp_curr)
        skel_prev = self._match_player_to_keypoints(player, kp_prev)

        if skel_curr is None or skel_prev is None:
            return "unknown"

        curr_map = skel_curr.keypoints_by_name
        prev_map = skel_prev.keypoints_by_name

        def _hand_vel(name):
            if name not in curr_map or name not in prev_map:
                return 0.0
            cx, cy = curr_map[name].xy
            px2, py2 = prev_map[name].xy
            return math.sqrt((cx - px2) ** 2 + (cy - py2) ** 2)

        left_vel = _hand_vel("left_hand")
        right_vel = _hand_vel("right_hand")

        if left_vel == 0.0 and right_vel == 0.0:
            return "unknown"
        return "left" if left_vel >= right_vel else "right"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self) -> list[ShotEvent]:
        """
        Run impact detection and return a list of ShotEvent objects.
        """
        direction_changes = self._ball_direction_changes()
        events: list[ShotEvent] = []
        last_impact_frame = -MIN_IMPACT_GAP  # allow first detection at frame 0

        for change_frame in direction_changes:
            # Enforce minimum gap between consecutive impacts
            if change_frame - last_impact_frame < MIN_IMPACT_GAP:
                continue

            # Ball must be visible at the change frame
            ball = self.ball_detections[change_frame]
            if ball is None or getattr(ball, "visibility", 0) == 0:
                continue

            # Players at the change frame
            players_frame = self.players_detections[change_frame]
            if players_frame is None:
                continue

            players_list = players_frame.players
            if not players_list:
                continue

            # Find the nearest player in metres
            kp_det = self.keypoints_detections[change_frame]
            if kp_det is None:
                continue

            ball_meters = self._project_to_meters(ball.asint(), kp_det)
            bx_m, by_m = ball_meters

            best_player = None
            best_dist_m = float("inf")

            for player in players_list:
                player_meters = self._project_to_meters(player.feet, kp_det)
                px_m, py_m = player_meters
                dist_m = math.sqrt((bx_m - px_m) ** 2 + (by_m - py_m) ** 2)
                if dist_m < best_dist_m:
                    best_dist_m = dist_m
                    best_player = player

            if best_player is None or best_dist_m >= PLAYER_DISTANCE_THRESHOLD:
                continue

            # Confirm arm motion of the nearest player within ±ARM_CONFIRM_WINDOW
            arm_confirmed = False
            for f in range(
                max(1, change_frame - ARM_CONFIRM_WINDOW),
                min(self.n_frames, change_frame + ARM_CONFIRM_WINDOW + 1),
            ):
                hand_vel = self._player_hand_velocity(best_player, f)
                if hand_vel > 0:
                    arm_confirmed = True
                    break

            if not arm_confirmed:
                continue

            # Build context windows
            w_start = max(0, change_frame - WINDOW_SIZE)
            w_end = min(self.n_frames, change_frame + WINDOW_SIZE + 1)

            # Match the hitting player to their skeleton in each frame
            player_keypoints_window = []
            for f in range(w_start, w_end):
                pkf = self.player_keypoints_detections[f] if f < len(self.player_keypoints_detections) else None
                matched = self._match_player_to_keypoints(best_player, pkf)
                player_keypoints_window.append(matched)
            ball_positions_window = []
            for f in range(w_start, w_end):
                b = self.ball_detections[f]
                if b is not None and getattr(b, "visibility", 0) == 1:
                    ball_positions_window.append(b)
                else:
                    ball_positions_window.append(None)

            # Project ball positions to metres
            ball_meters_window = []
            for f in range(w_start, w_end):
                b = self.ball_detections[f]
                kp = self.keypoints_detections[f]
                if b is None or kp is None or getattr(b, "visibility", 0) == 0:
                    ball_meters_window.append(None)
                else:
                    try:
                        bm = self._project_to_meters(b.asint(), kp)
                        ball_meters_window.append(bm)
                    except Exception:
                        ball_meters_window.append(None)

            # Player projected position
            player_meters = self._project_to_meters(best_player.feet, kp_det)

            # Hitting hand: identify which hand had higher velocity at the impact
            hitting_hand = self._dominant_hitting_hand(best_player, change_frame)

            event = ShotEvent(
                frame=change_frame,
                player_id=best_player.id,
                ball_position=ball.xy,
                ball_position_proj_meters=ball_meters,
                player_position_proj_meters=player_meters,
                player_keypoints_window=player_keypoints_window,
                ball_positions_window=ball_positions_window,
                ball_meters_window=ball_meters_window,
                hitting_hand=hitting_hand,
            )
            events.append(event)
            last_impact_frame = change_frame

        return events


# ---------------------------------------------------------------------------
# ShotClassifier
# ---------------------------------------------------------------------------


class ShotClassifier:
    """
    Rule-based classifier that maps ShotEvents to ShotTypes.

    Parameters
    ----------
    fps:
        Video frames per second (used for speed computation).
    frame_height:
        Video frame height in pixels (used for pixel-dy threshold).
    """

    SMASH_MIN_SPEED = 5.0    # m/s (lowered — court speed is 2D approximation)
    LOB_MAX_SPEED = 15.0     # m/s
    DRIVE_MIN_SPEED = 4.0    # m/s
    PIXEL_DY_RATIO = 0.01    # lowered for sensitivity
    NET_ZONE_THRESHOLD = 5.0  # metres
    HEAD_FRAME_COUNT = 2      # lowered — 2 frames is enough to confirm overhead

    def __init__(self, fps: float, frame_height: int) -> None:
        self.fps = fps
        self.frame_height = frame_height
        self._pixel_dy_threshold = self.PIXEL_DY_RATIO * frame_height

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(
        self, events: list[ShotEvent]
    ) -> list[tuple[ShotEvent, ShotType]]:
        """Classify each ShotEvent and return (event, ShotType) pairs."""
        results: list[tuple[ShotEvent, ShotType]] = []
        for event in events:
            features = self._extract_features(event)
            shot_type = self._apply_rules(features)
            print(
                f"shot_classifier: frame={event.frame} player={event.player_id} "
                f"hand={event.hitting_hand} above_head={features.hand_above_head} "
                f"above_shoulder={features.hand_above_shoulder} "
                f"ball_dy={features.ball_pixel_dy:.1f} speed={features.ball_court_speed:.1f}m/s "
                f"zone={features.player_court_zone} → {shot_type.value}"
            )
            results.append((event, shot_type))
        return results

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def _extract_features(self, event: ShotEvent) -> ShotFeatures:
        """Derive ShotFeatures from a ShotEvent's context windows."""
        window_kp = event.player_keypoints_window
        window_bp = event.ball_positions_window
        window_bm = event.ball_meters_window
        hitting_hand = event.hitting_hand

        n = len(window_kp)
        mid = n // 2

        hand_key = f"{hitting_hand}_hand"
        shoulder_key = f"{hitting_hand}_shoulder"

        # ---- hand position relative to head / shoulder ----
        above_head_count = 0
        above_shoulder_count = 0
        for pk in window_kp:
            if pk is None:
                continue
            try:
                # pk is a PlayerKeypoints (single player skeleton)
                kp_map = pk.keypoints_by_name if hasattr(pk, 'keypoints_by_name') else {}
                if not kp_map or hand_key not in kp_map or "head" not in kp_map:
                    continue
                hand_y = kp_map[hand_key].xy[1]
                head_y = kp_map["head"].xy[1]
                # In pixel coords, smaller y = higher on screen
                if hand_y < head_y:
                    above_head_count += 1
                if shoulder_key in kp_map:
                    shoulder_y = kp_map[shoulder_key].xy[1]
                    if hand_y < shoulder_y:
                        above_shoulder_count += 1
            except (KeyError, AttributeError, TypeError):
                continue

        hand_above_head = above_head_count >= self.HEAD_FRAME_COUNT
        hand_above_shoulder = above_shoulder_count >= self.HEAD_FRAME_COUNT

        # ---- ball pixel dy (average per-frame Y change over 3 frames after impact) ----
        ball_pixel_dy = 0.0
        try:
            y_mid = window_bp[mid].xy[1]
            y_mid3 = window_bp[mid + 3].xy[1]
            ball_pixel_dy = (y_mid3 - y_mid) / 3.0
        except (IndexError, AttributeError, TypeError):
            pass

        # ---- ball court speed (m/s) using metres window ----
        ball_court_speed = 0.0
        try:
            pos_mid = window_bm[mid]
            pos_mid2 = window_bm[mid + 2]
            if pos_mid is not None and pos_mid2 is not None:
                dx = pos_mid2[0] - pos_mid[0]
                dy = pos_mid2[1] - pos_mid[1]
                dist = math.sqrt(dx * dx + dy * dy)
                time_elapsed = 2.0 / self.fps
                ball_court_speed = dist / time_elapsed
        except (IndexError, TypeError, ZeroDivisionError):
            pass

        # ---- player court zone ----
        player_y = event.player_position_proj_meters[1]
        if abs(player_y) < self.NET_ZONE_THRESHOLD:
            player_court_zone = "net"
        else:
            player_court_zone = "baseline"

        return ShotFeatures(
            hand_above_head=hand_above_head,
            hand_above_shoulder=hand_above_shoulder,
            ball_pixel_dy=ball_pixel_dy,
            ball_court_speed=ball_court_speed,
            player_court_zone=player_court_zone,
        )

    # ------------------------------------------------------------------
    # Rule engine
    # ------------------------------------------------------------------

    def _apply_rules(self, f: ShotFeatures) -> ShotType:
        """Apply classification rules in priority order; first match wins."""
        # 1. Smash: hand above head + ball going down (or high speed)
        if f.hand_above_head and (f.ball_pixel_dy > 0 or f.ball_court_speed > self.SMASH_MIN_SPEED):
            return ShotType.SMASH

        # 2. Lob: ball going clearly up (large negative pixel dy) + slow
        if (
            f.ball_pixel_dy < -self._pixel_dy_threshold
            and f.ball_court_speed < self.LOB_MAX_SPEED
        ):
            return ShotType.LOB

        # 3. Bandeja/Vibora: hand above shoulder (but not smash)
        if f.hand_above_shoulder:
            return ShotType.BANDEJA_VIBORA

        # 4. Volley: net zone + hand not above shoulder
        if f.player_court_zone == "net" and not f.hand_above_shoulder:
            return ShotType.VOLLEY

        # 5. Drive: baseline + hand not above shoulder + fast ball
        if (
            f.player_court_zone == "baseline"
            and not f.hand_above_shoulder
            and f.ball_court_speed > self.DRIVE_MIN_SPEED
        ):
            return ShotType.DRIVE

        # 6. Unknown: no rule matched
        return ShotType.UNKNOWN
