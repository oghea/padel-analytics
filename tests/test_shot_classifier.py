"""Tests for ShotClassifier."""

import pytest
from unittest.mock import MagicMock


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

def _make_keypoint(xy):
    """Create a mock keypoint with an xy attribute."""
    kp = MagicMock()
    kp.xy = xy
    return kp


def _make_player_keypoints(hand_xy, head_xy, shoulder_xy, hitting_hand="right"):
    """
    Create a mock PlayerKeypoints (skeleton) for a single frame.

    Parameters
    ----------
    hand_xy:
        (x, y) for the hitting hand (right_hand or left_hand).
    head_xy:
        (x, y) for the head keypoint.
    shoulder_xy:
        (x, y) for the shoulder on the hitting side.
    hitting_hand:
        "right" or "left".
    """
    skeleton = MagicMock()

    right_hand_xy = hand_xy if hitting_hand == "right" else (hand_xy[0] + 100, hand_xy[1])
    left_hand_xy  = hand_xy if hitting_hand == "left"  else (hand_xy[0] - 100, hand_xy[1])
    right_shoulder_xy = shoulder_xy if hitting_hand == "right" else (shoulder_xy[0] + 100, shoulder_xy[1])
    left_shoulder_xy  = shoulder_xy if hitting_hand == "left"  else (shoulder_xy[0] - 100, shoulder_xy[1])

    kp_map = {
        "right_hand":     _make_keypoint(right_hand_xy),
        "left_hand":      _make_keypoint(left_hand_xy),
        "head":           _make_keypoint(head_xy),
        "right_shoulder": _make_keypoint(right_shoulder_xy),
        "left_shoulder":  _make_keypoint(left_shoulder_xy),
        "torso":          _make_keypoint((head_xy[0], head_xy[1] + 80)),
    }
    skeleton.keypoints_by_name = kp_map
    skeleton.__getitem__ = lambda self, name: kp_map[name]
    return skeleton


def _make_event(
    hand_positions,
    head_y,
    shoulder_y,
    ball_positions,
    player_y,
    hitting_hand="right",
):
    """
    Build a ShotEvent from simplified inputs.

    Parameters
    ----------
    hand_positions : list of (x, y) tuples — 10 entries, one per window frame.
    head_y         : Y pixel coordinate of the head (constant across frames).
    shoulder_y     : Y pixel coordinate of the hitting shoulder (constant).
    ball_positions : list of 10 (x, y) pixel tuples.
                     First 5 = before impact, last 5 = after impact.
    player_y       : player court Y in metres (used for zone check).
    hitting_hand   : "right" or "left".
    """
    from analytics.shot_classifier import ShotEvent

    assert len(hand_positions) == 10
    assert len(ball_positions) == 10

    # Build player_keypoints_window: one skeleton per frame
    player_keypoints_window = []
    for hand_xy in hand_positions:
        skel = _make_player_keypoints(
            hand_xy=hand_xy,
            head_xy=(hand_xy[0], head_y),
            shoulder_xy=(hand_xy[0], shoulder_y),
            hitting_hand=hitting_hand,
        )
        player_keypoints_window.append(skel)

    # Build ball_positions_window (pixel positions as mock objects with .xy)
    ball_positions_window = []
    for bx, by in ball_positions:
        b = MagicMock()
        b.xy = (float(bx), float(by))
        ball_positions_window.append(b)

    # Build ball_meters_window using rough 0.01 scale
    ball_meters_window = [(bx * 0.01, by * 0.01) for bx, by in ball_positions]

    event = ShotEvent(
        frame=10,
        player_id=1,
        ball_position=ball_positions[5],
        ball_position_proj_meters=(ball_positions[5][0] * 0.01, ball_positions[5][1] * 0.01),
        player_position_proj_meters=(0.0, player_y),
        player_keypoints_window=player_keypoints_window,
        ball_positions_window=ball_positions_window,
        ball_meters_window=ball_meters_window,
        hitting_hand=hitting_hand,
    )
    return event


# ---------------------------------------------------------------------------
# Shared classifier factory
# ---------------------------------------------------------------------------

FPS = 30.0
FRAME_HEIGHT = 1080


def _make_classifier():
    from analytics.shot_classifier import ShotClassifier
    return ShotClassifier(fps=FPS, frame_height=FRAME_HEIGHT)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestShotClassifier:

    # -----------------------------------------------------------------------
    # Test 1: Smash
    # -----------------------------------------------------------------------
    def test_classifies_smash(self):
        """
        Hand well above head, ball going DOWN after impact, high speed.
        Expected: ShotType.SMASH
        """
        from analytics.shot_classifier import ShotType

        # Hand at Y=200, head at Y=350 → hand Y (200) < head Y (350) → above head ✓
        hand_positions = [(300, 200)] * 10

        # Ball going DOWN (y increases in pixel space) after impact and at high speed.
        # Window: 10 frames. mid = index 5 (impact frame).
        # ball_pixel_dy: average dy across frames 6, 7, 8 → each dy = +16 → avg = 16 > 0 ✓
        # ball_court_speed: mid=5 (400,500), mid+2=7 (500,532) in meters:
        #   dx = (500-400)*0.01 = 1.0m, dy = (532-500)*0.01 = 0.32m
        #   dist = sqrt(1.0^2 + 0.32^2) ≈ 1.05m, time = 2/30 s → speed ≈ 15.7 m/s > 12 ✓
        ball_positions = (
            [(400, 500), (400, 500), (400, 500), (400, 500), (400, 500)]
            + [(400, 500), (440, 516), (500, 532), (560, 548), (620, 564)]
        )

        event = _make_event(
            hand_positions=hand_positions,
            head_y=350,
            shoulder_y=400,
            ball_positions=ball_positions,
            player_y=-7.0,
            hitting_hand="right",
        )

        classifier = _make_classifier()
        results = classifier.classify([event])

        assert len(results) == 1
        _, shot_type = results[0]
        assert shot_type == ShotType.SMASH, f"Expected SMASH, got {shot_type}"

    # -----------------------------------------------------------------------
    # Test 2: Lob
    # -----------------------------------------------------------------------
    def test_classifies_lob(self):
        """
        Hand below shoulder, ball going UP after impact (y decreases), slow speed.
        Expected: ShotType.LOB
        """
        from analytics.shot_classifier import ShotType

        # Hand at Y=450, shoulder at Y=400 → hand Y (450) > shoulder Y (400) → NOT above shoulder ✓
        hand_positions = [(300, 450)] * 10

        # Ball going UP (y decreases in pixel space) after impact, slow speed.
        # ball_pixel_dy: (y[mid+3] - y[mid]) / 3 = (428 - 500) / 3 = -24 < -21.6 (= 0.02*1080) ✓
        # ball_court_speed: mid=5 (400,500), mid+2=7 (400,452)
        #   dist = (48px)*0.01 = 0.48m in 2/30s → speed ≈ 7.2 m/s < 12 ✓
        ball_positions = (
            [(400, 500), (400, 500), (400, 500), (400, 500), (400, 500)]
            + [(400, 500), (400, 476), (400, 452), (400, 428), (400, 404)]
        )

        event = _make_event(
            hand_positions=hand_positions,
            head_y=350,
            shoulder_y=400,
            ball_positions=ball_positions,
            player_y=-7.0,
            hitting_hand="right",
        )

        classifier = _make_classifier()
        results = classifier.classify([event])

        assert len(results) == 1
        _, shot_type = results[0]
        assert shot_type == ShotType.LOB, f"Expected LOB, got {shot_type}"

    # -----------------------------------------------------------------------
    # Test 3: Bandeja/Vibora
    # -----------------------------------------------------------------------
    def test_classifies_bandeja_vibora(self):
        """
        Hand above shoulder but NOT above head, ball roughly flat at moderate speed.
        Expected: ShotType.BANDEJA_VIBORA
        """
        from analytics.shot_classifier import ShotType

        # Hand at Y=380, shoulder at Y=400, head at Y=350
        # hand Y (380) < shoulder Y (400) → above shoulder ✓
        # hand Y (380) > head Y (350) → NOT above head ✓
        hand_positions = [(300, 380)] * 10

        # Flat ball, moderate speed (< 12 m/s so smash is excluded).
        # ball_court_speed: mid=5 (400,500), mid+2=7 (450,502)
        #   dx = 50px*0.01 = 0.5m, dy = 2px*0.01 = 0.02m
        #   dist ≈ 0.5m in 2/30s → speed ≈ 7.5 m/s < 12 ✓
        # ball_pixel_dy: frames 6,7,8 → dy ≈ 1 → small positive (not lob threshold)
        ball_positions = (
            [(400, 500), (400, 500), (400, 500), (400, 500), (400, 500)]
            + [(400, 500), (420, 501), (450, 502), (480, 503), (510, 504)]
        )

        event = _make_event(
            hand_positions=hand_positions,
            head_y=350,
            shoulder_y=400,
            ball_positions=ball_positions,
            player_y=-7.0,
            hitting_hand="right",
        )

        classifier = _make_classifier()
        results = classifier.classify([event])

        assert len(results) == 1
        _, shot_type = results[0]
        assert shot_type == ShotType.BANDEJA_VIBORA, f"Expected BANDEJA_VIBORA, got {shot_type}"

    # -----------------------------------------------------------------------
    # Test 4: Volley
    # -----------------------------------------------------------------------
    def test_classifies_volley(self):
        """
        Player in net zone (|player_y| < 5m), hand below shoulder.
        Expected: ShotType.VOLLEY
        """
        from analytics.shot_classifier import ShotType

        # Hand at Y=450, shoulder at Y=400 → NOT above shoulder ✓
        hand_positions = [(300, 450)] * 10

        # Flat ball, slow (not enough for drive), net zone
        ball_positions = (
            [(400, 500), (400, 500), (400, 500), (400, 500), (400, 500)]
            + [(400, 500), (420, 501), (440, 502), (460, 503), (480, 504)]
        )

        event = _make_event(
            hand_positions=hand_positions,
            head_y=350,
            shoulder_y=400,
            ball_positions=ball_positions,
            player_y=-3.0,  # net zone: |y|=3.0 < 5.0 ✓
            hitting_hand="right",
        )

        classifier = _make_classifier()
        results = classifier.classify([event])

        assert len(results) == 1
        _, shot_type = results[0]
        assert shot_type == ShotType.VOLLEY, f"Expected VOLLEY, got {shot_type}"

    # -----------------------------------------------------------------------
    # Test 5: Drive
    # -----------------------------------------------------------------------
    def test_classifies_drive(self):
        """
        Player at baseline (|player_y| >= 5m), hand below shoulder, fast ball.
        Expected: ShotType.DRIVE
        """
        from analytics.shot_classifier import ShotType

        # Hand at Y=450, shoulder at Y=400 → NOT above shoulder ✓
        hand_positions = [(300, 450)] * 10

        # Fast ball: mid=5 (400,500), mid+2=7 (750,500)
        #   dx = 350px*0.01 = 3.5m in 2/30s → speed ≈ 52.5 m/s > 8 ✓
        # ball_pixel_dy: dy ≈ 0 (flat) → not lob
        ball_positions = (
            [(400, 500), (400, 500), (400, 500), (400, 500), (400, 500)]
            + [(400, 500), (550, 500), (750, 500), (900, 500), (1050, 500)]
        )

        event = _make_event(
            hand_positions=hand_positions,
            head_y=350,
            shoulder_y=400,
            ball_positions=ball_positions,
            player_y=-7.0,  # baseline: |y|=7.0 >= 5.0 ✓
            hitting_hand="right",
        )

        classifier = _make_classifier()
        results = classifier.classify([event])

        assert len(results) == 1
        _, shot_type = results[0]
        assert shot_type == ShotType.DRIVE, f"Expected DRIVE, got {shot_type}"

    # -----------------------------------------------------------------------
    # Test 6: Unknown
    # -----------------------------------------------------------------------
    def test_classifies_unknown(self):
        """
        Slow ball, baseline zone, hand below shoulder — no rule matches → UNKNOWN.
        Expected: ShotType.UNKNOWN
        """
        from analytics.shot_classifier import ShotType

        # Hand at Y=450, shoulder at Y=400 → NOT above shoulder ✓
        hand_positions = [(300, 450)] * 10

        # Very slow ball and tiny positive dy (not lob).
        # mid=5 (400,500), mid+2=7 (402,502)
        #   dist = sqrt((0.02)^2 + (0.02)^2) ≈ 0.028m in 2/30s → speed ≈ 0.42 m/s < 8 ✓
        # ball_pixel_dy: frames 6,7,8 → dy = 1 each → avg = 1 > 0 (not lob)
        ball_positions = (
            [(400, 500), (400, 500), (400, 500), (400, 500), (400, 500)]
            + [(400, 500), (401, 501), (402, 502), (403, 503), (404, 504)]
        )

        event = _make_event(
            hand_positions=hand_positions,
            head_y=350,
            shoulder_y=400,
            ball_positions=ball_positions,
            player_y=-7.0,  # baseline
            hitting_hand="right",
        )

        classifier = _make_classifier()
        results = classifier.classify([event])

        assert len(results) == 1
        _, shot_type = results[0]
        assert shot_type == ShotType.UNKNOWN, f"Expected UNKNOWN, got {shot_type}"
