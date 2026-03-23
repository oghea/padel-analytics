"""Tests for BallVelocityEstimator."""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch


class TestBallVelocityEstimator:
    """Test ball velocity estimation logic."""

    def _make_projected_court(self):
        """Create a mock ProjectedCourt."""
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
            players_detections=[None, None],
            ball_detections=[ball_t0, ball_t1],
            keypoints_detections=[keypoints, keypoints],
        )
        data, velocity = estimator.estimate_velocity(
            frame_t0=0, frame_t1=1, impact_type=ImpactType.FLOOR,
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
            frame_t0=0, frame_t1=1, impact_type=ImpactType.FLOOR,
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
                frame_t0=0, frame_t1=0, impact_type=ImpactType.FLOOR,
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
                frame_t0=0, frame_t1=1, impact_type=ImpactType.FLOOR,
            )
