"""Tests for ImpactDetector."""

import math
import numpy as np
import pytest
from unittest.mock import MagicMock


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

def _make_ball(x, y, visibility=1):
    """Create a mock Ball with xy, visibility, and asint()."""
    ball = MagicMock()
    ball.xy = (float(x), float(y))
    ball.visibility = visibility
    ball.asint.return_value = (int(x), int(y))
    return ball


def _make_player(player_id, feet_x, feet_y):
    """Create a mock Player with id and feet."""
    player = MagicMock()
    player.id = player_id
    player.feet = (int(feet_x), int(feet_y))
    return player


def _make_players(player_list):
    """Create a mock Players container from a list of Player mocks."""
    players = MagicMock()
    players.players = player_list
    players.__iter__ = lambda self: iter(self.players)
    return players


def _make_player_keypoints(
    left_hand_xy,
    right_hand_xy,
    torso_xy,
    head_xy,
    left_shoulder_xy,
    right_shoulder_xy,
):
    """
    Create a mock PlayerKeypoints with keypoints_by_name dict and __getitem__.
    """
    skeleton = MagicMock()

    def _kp(xy):
        kp = MagicMock()
        kp.xy = xy
        return kp

    kp_map = {
        "left_hand": _kp(left_hand_xy),
        "right_hand": _kp(right_hand_xy),
        "torso": _kp(torso_xy),
        "head": _kp(head_xy),
        "left_shoulder": _kp(left_shoulder_xy),
        "right_shoulder": _kp(right_shoulder_xy),
    }
    skeleton.keypoints_by_name = kp_map
    skeleton.__getitem__ = lambda self, name: kp_map[name]
    return skeleton


def _make_players_keypoints(keypoints_list):
    """Create a mock PlayersKeypoints with players_keypoints list."""
    pk = MagicMock()
    pk.players_keypoints = keypoints_list
    pk.__iter__ = lambda self: iter(self.players_keypoints)
    return pk


def _make_court():
    """
    Create a mock ProjectedCourt.

    * homography_matrix → np.eye(3)
    * project_point     → passthrough (returns point as float tuple)
    * shift_point_origin("meters") → scale by 0.01
    """
    court = MagicMock()
    court.homography_matrix.return_value = np.eye(3)
    court.project_point.side_effect = lambda point, homography_matrix: (
        float(point[0]),
        float(point[1]),
    )
    court.court_keypoints.shift_point_origin.side_effect = (
        lambda point, dimension: (
            (point[0] * 0.01, point[1] * 0.01)
            if dimension == "meters"
            else point
        )
    )
    return court


def _make_keypoints_detection():
    """Plain MagicMock for court keypoints (Keypoints) per frame."""
    return MagicMock()


# ---------------------------------------------------------------------------
# Test data builders
# ---------------------------------------------------------------------------

def _build_scenario_direction_change():
    """
    10 frames.

    Ball trajectory:
        frames 0-5 : moving right  x = 100, 108, 116, 124, 132, 140   y = 500
        frames 5-9 : moving left   x = 140, 132, 124, 116, 108        y = 500

    Direction change detected at frame 5 (the turning point).

    Player 1 at (140, 500) — right next to the ball at the change point.
    Keypoints: hand motion is > 0 for all frames (so arm is confirmed).
    """
    n = 10
    xs_right = [100 + 8 * i for i in range(6)]       # 100→140
    xs_left  = [140 - 8 * i for i in range(5)]       # 140→108
    xs = xs_right + xs_left[1:]                       # avoid duplicate at idx 5

    ball_detections = [_make_ball(xs[i], 500) for i in range(n)]
    player = _make_player(player_id=1, feet_x=140, feet_y=500)
    players_detections = [_make_players([player]) for _ in range(n)]

    # Skeleton: torso near player feet; hands move noticeably each frame
    def _skel(frame_idx):
        hand_x = 140 + 5 * math.sin(frame_idx)       # oscillates ≠ 0 motion
        hand_y = 400 + 5 * math.cos(frame_idx)
        return _make_player_keypoints(
            left_hand_xy=(hand_x, hand_y),
            right_hand_xy=(hand_x + 10, hand_y),
            torso_xy=(140, 480),
            head_xy=(140, 430),
            left_shoulder_xy=(130, 460),
            right_shoulder_xy=(150, 460),
        )

    player_keypoints_detections = [
        _make_players_keypoints([_skel(i)]) for i in range(n)
    ]
    keypoints_detections = [_make_keypoints_detection() for _ in range(n)]
    court = _make_court()

    return (
        ball_detections,
        players_detections,
        player_keypoints_detections,
        keypoints_detections,
        court,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestImpactDetector:

    def _make_detector(
        self,
        ball_detections,
        players_detections,
        player_keypoints_detections,
        keypoints_detections,
        court,
        fps=30.0,
        frame_height=1080,
    ):
        from analytics.shot_classifier import ImpactDetector
        return ImpactDetector(
            ball_detections=ball_detections,
            players_detections=players_detections,
            player_keypoints_detections=player_keypoints_detections,
            keypoints_detections=keypoints_detections,
            projected_court=court,
            fps=fps,
            frame_height=frame_height,
        )

    # ---------------------------------------------------------------
    # Test 1: standard direction change with nearby player + arm motion
    # ---------------------------------------------------------------
    def test_detects_impact_on_ball_direction_change(self):
        """Ball reversal near a player with arm motion → 1 ShotEvent."""
        (
            ball_detections,
            players_detections,
            player_keypoints_detections,
            keypoints_detections,
            court,
        ) = _build_scenario_direction_change()

        detector = self._make_detector(
            ball_detections,
            players_detections,
            player_keypoints_detections,
            keypoints_detections,
            court,
        )
        events = detector.detect()

        assert len(events) == 1, f"Expected 1 event, got {len(events)}"
        event = events[0]
        # Change point is at frame 5
        assert 4 <= event.frame <= 6, f"Expected frame ~5, got {event.frame}"
        assert event.player_id == 1

    # ---------------------------------------------------------------
    # Test 2: invisible ball at reversal → no event
    # ---------------------------------------------------------------
    def test_skips_invisible_ball(self):
        """Ball visibility=0 at reversal frame → no impact detected."""
        (
            ball_detections,
            players_detections,
            player_keypoints_detections,
            keypoints_detections,
            court,
        ) = _build_scenario_direction_change()

        # The direction-change is at frame 5; mark frame 4 invisible
        # so the triplet (3,4,5) fails visibility check — also mark frame 5
        ball_detections[4] = _make_ball(ball_detections[4].xy[0], 500, visibility=0)
        ball_detections[5] = _make_ball(ball_detections[5].xy[0], 500, visibility=0)

        detector = self._make_detector(
            ball_detections,
            players_detections,
            player_keypoints_detections,
            keypoints_detections,
            court,
        )
        events = detector.detect()

        assert len(events) == 0, f"Expected 0 events, got {len(events)}"

    # ---------------------------------------------------------------
    # Test 3: player is far away → no event
    # ---------------------------------------------------------------
    def test_no_impact_when_no_player_nearby(self):
        """Ball reversal but nearest player is >2 m away → no impact."""
        (
            ball_detections,
            players_detections,
            player_keypoints_detections,
            keypoints_detections,
            court,
        ) = _build_scenario_direction_change()

        # Move the player far away: feet_x=9000, feet_y=500
        # With the 0.01 pixel→metre scale factor:
        #   ball_meters  ≈ (140*0.01, 500*0.01) = (1.4, 5.0)
        #   player_meters ≈ (9000*0.01, 500*0.01) = (90.0, 5.0)
        #   distance ≈ 88.6 m  >> 2.0 m threshold
        far_player = _make_player(player_id=2, feet_x=9000, feet_y=500)
        players_detections_far = [_make_players([far_player]) for _ in range(10)]

        detector = self._make_detector(
            ball_detections,
            players_detections_far,
            player_keypoints_detections,
            keypoints_detections,
            court,
        )
        events = detector.detect()

        assert len(events) == 0, f"Expected 0 events, got {len(events)}"
