from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ServoCommand:
    """Robot-frame differential-drive command."""

    linear_mps: float
    angular_rps: float
    should_stop: bool
    reason: str


@dataclass(frozen=True)
class VisualServoController:
    """Map model outputs into a stable visual-servo action.

    The perception model predicts a normalized horizontal target offset in
    camera coordinates. This controller converts it into a differential-drive
    velocity command: turn toward the target, drive forward when centered, and
    stop when the target fills the image or disappears.
    """

    max_linear_mps: float = 0.22
    max_angular_rps: float = 1.4
    angular_gain: float = 1.25
    centered_offset: float = 0.08
    lost_visibility_threshold: float = 0.55
    close_area_threshold: float = 0.18

    def command(
        self,
        offset: float,
        visibility: float,
        area_fraction: float | None = None,
    ) -> ServoCommand:
        offset = _clamp(offset, -1.0, 1.0)
        visibility = _clamp(visibility, 0.0, 1.0)
        area_fraction = 0.0 if area_fraction is None else _clamp(area_fraction, 0.0, 1.0)

        if visibility < self.lost_visibility_threshold:
            return ServoCommand(
                linear_mps=0.0,
                angular_rps=0.35,
                should_stop=False,
                reason="searching",
            )

        if area_fraction >= self.close_area_threshold:
            return ServoCommand(
                linear_mps=0.0,
                angular_rps=0.0,
                should_stop=True,
                reason="docked",
            )

        turn = _clamp(-self.angular_gain * offset, -self.max_angular_rps, self.max_angular_rps)
        alignment = max(0.0, 1.0 - abs(offset))
        forward = self.max_linear_mps * alignment

        if abs(offset) > self.centered_offset:
            forward *= 0.45

        return ServoCommand(
            linear_mps=forward,
            angular_rps=turn,
            should_stop=False,
            reason="tracking",
        )


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))

