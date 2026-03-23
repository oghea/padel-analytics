"""Ball velocity estimation between two video frames."""

from __future__ import annotations

from enum import Enum
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING
import numpy as np
import cv2

if TYPE_CHECKING:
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
