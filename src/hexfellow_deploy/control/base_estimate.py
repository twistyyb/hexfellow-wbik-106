"""Base pose estimators for WholeBodyPinkIK's base_estimate hook.

PredictedBaseEstimate compensates odometry delay: it takes the latest report and integrates the base
velocities the controller has commanded since the report was measured. It uses only the odometry report
and the controller's own commands, never simulator truth.
"""
from collections import deque

import numpy as np


class PredictedBaseEstimate:
    """Odometry pose predicted forward to the control time from commanded base velocities.

    assumed_delay_s: if set, the report is taken to have been measured this long before it was received
    (for hardware whose report timestamps are unreliable); otherwise the report's own timestamp_s is used.
    max_horizon_s: never predict further ahead than this.
    """

    def __init__(self, assumed_delay_s=None, max_horizon_s=0.3, history_s=1.0):
        if assumed_delay_s is not None and not (np.isfinite(assumed_delay_s) and assumed_delay_s >= 0):
            raise ValueError("assumed_delay_s must be finite and non-negative")
        if not (np.isfinite(max_horizon_s) and max_horizon_s >= 0):
            raise ValueError("max_horizon_s must be finite and non-negative")
        self.assumed_delay_s, self.max_horizon_s, self.history_s = assumed_delay_s, float(max_horizon_s), history_s
        self.commands = deque()       # (time the command took effect, odometry-frame velocity [vx, vy, wz])
        self.last_horizon_s = 0.

    def record_command(self, time_s, velocity_world):
        self.commands.append((float(time_s), np.asarray(velocity_world, dtype=float).copy()))
        while self.commands and self.commands[0][0] < time_s - self.history_s:
            self.commands.popleft()

    def _commanded_motion(self, start_s, end_s):
        """Integral of commanded velocity over [start_s, end_s]; commands hold until the next one."""
        motion = np.zeros(3)
        items = list(self.commands)
        for i, (t, velocity) in enumerate(items):
            t_next = items[i + 1][0] if i + 1 < len(items) else end_s
            overlap = min(t_next, end_s) - max(t, start_s)
            if overlap > 0:
                motion += velocity * overlap
        return motion

    def __call__(self, report, control_timestamp_s):
        pose = np.asarray(report["odom"], dtype=float)
        measured_s = (report["received_s"] - self.assumed_delay_s if self.assumed_delay_s is not None
                      else report["timestamp_s"])
        horizon = float(np.clip(control_timestamp_s - measured_s, 0., self.max_horizon_s))
        self.last_horizon_s = horizon
        predicted = pose + self._commanded_motion(control_timestamp_s - horizon, control_timestamp_s)
        yaw = predicted[2]
        c, s = np.cos(yaw), np.sin(yaw)
        if self.commands:
            velocity = self.commands[-1][1].copy()
        else:
            vx, vy, wz = report["body_velocity"]
            velocity = np.array([c * vx - s * vy, s * vx + c * vy, wz])
        return predicted, velocity
