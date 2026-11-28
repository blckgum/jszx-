"""Render one real camera frame with the current burn-in layer for palette review.

Usage:
    python docs/design/screens/burnin.py

Writes docs/design/screens/burnin-v3.png (960x540). The overlay comes from
analysis.visualization, so this doubles as a regression check for the v3 palette:
neutral boxes, near-black badges with a 1px risk edge, dimmed alert banner.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from analysis.conflict import ConflictAssessment, RiskLevel  # noqa: E402
from analysis.speed import SpeedReading  # noqa: E402
from analysis.visualization import EnhancedConflictVisualizer, trajectory_color  # noqa: E402

HERE = Path(__file__).resolve().parent
FRAME = HERE / "frame-night.png"
OUT = HERE / "burnin-v3.png"

# Pixel geometry roughly follows the demo frame: white car right of centre,
# pedestrian pair walking away below it.
CAR_BOX = (598, 158, 742, 292)
PED_BOX = (512, 300, 562, 414)


class FrameCalibrator:
    """Map ground metres to this frame so trajectories land near the car."""

    def ground_to_pixel_checked(self, u: float, v: float):
        return 480.0 + u * 42.0, 300.0 - v * 42.0


def main() -> None:
    frame = cv2.imread(str(FRAME))
    if frame is None:
        raise SystemExit(f"missing frame: {FRAME}")

    viz = EnhancedConflictVisualizer(FrameCalibrator(), speed_limit_kmh=30.0)

    car = SpeedReading(
        track_id=21, category="vehicle", x_m=4.52, y_m=0.19,
        vx_ms=0.0, vy_ms=4.2, speed_ms=4.2, speed_kmh=22.4,
        is_speeding=False, heading_deg=90.0, is_reliable=True,
    )
    ped = SpeedReading(
        track_id=88, category="pedestrian", x_m=1.36, y_m=-2.71,
        vx_ms=0.0, vy_ms=-1.3, speed_ms=1.3, speed_kmh=4.7,
        is_speeding=False, heading_deg=270.0, is_reliable=True,
    )
    conflict = ConflictAssessment(
        veh_track_id=21, ped_track_id=88, risk_level=RiskLevel.LEVEL_3_CRITICAL,
        risk_desc="crit", veh_speed_kmh=22.4, ped_speed_ms=1.3,
        current_distance_m=1.2, min_distance_m=0.4, ttc_seconds=1.2,
        pet_seconds=0.3, collision_prob=0.41, conflict_ground_xy=(2.0, -1.0),
        mttc_seconds=1.2, drac_ms2=3.2, conflict_model="obb_ssm",
    )

    for speed in (car, ped):
        viz.draw_future_trajectory(frame, speed, 2.5, 5, trajectory_color(None))

    viz.draw_conflict_link(frame, conflict, {21: car, 88: ped})
    viz.draw_speed_badge(frame, CAR_BOX, car, conflict)
    viz.draw_speed_badge(frame, PED_BOX, ped, conflict)
    viz.draw_hud_banner(frame, [conflict])

    cv2.imwrite(str(OUT), frame)
    print(f"{OUT} {frame.shape}")


if __name__ == "__main__":
    main()
