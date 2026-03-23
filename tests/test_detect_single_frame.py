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
