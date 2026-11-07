"""Simulated base wheel odometry with configurable delay, rate, drift and noise.

Reports match the hardware endpoint's convention (robotics/hardware/
hexfellow_endpoint.py): planar pose [x, y, yaw] relative to the pose at
startup, yaw unwrapped, and measured body velocity [vx, vy, wz]. The simulator's
true base pose stays inside this sensor; only the corrupted report leaves it.

Defaults are ideal (no delay, no drift, no noise, every physics step), so the
odometry pose equals the true pose relative to startup. Each setting is meant to
be replaced by a value measured on the real robot.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class OdometrySettings:
    delay_s: float = 0.         # report latency: a report becomes readable this long after it is measured
    rate_hz: float = 0.         # report rate; 0 publishes every physics step
    xy_scale: float = 1.        # wheel distance scale error, e.g. 1.02 reads 2% long
    yaw_scale: float = 1.       # heading scale error
    xy_noise_m: float = 0.      # white noise on each reported x and y (not accumulated)
    yaw_noise_rad: float = 0.   # white noise on each reported yaw
    seed: int = 0

    def __post_init__(self):
        for name in ('delay_s', 'rate_hz', 'xy_noise_m', 'yaw_noise_rad'):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'Odometry {name} must be finite and nonnegative')
        for name in ('xy_scale', 'yaw_scale'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'Odometry {name} must be finite and positive')

    @property
    def ideal(self):
        return self == OdometrySettings(seed=self.seed)


def _rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


class SimulatedOdometry:
    def __init__(self, model, data, base_joints, settings=None, *, time_s=0.):
        self.settings = OdometrySettings() if settings is None else settings
        self.qpos = [int(model.joint(name).qposadr[0]) for name in base_joints]
        self.dofs = [int(model.joint(name).dofadr[0]) for name in base_joints]
        self.rng = np.random.default_rng(self.settings.seed)
        self.origin = self._true_pose(data)
        self.previous = np.zeros(3)          # ideal pose relative to startup, last sample
        self.pose = np.zeros(3)              # drifted pose before report noise
        self.sequence = 0
        self.next_sample_s = time_s
        self.pending = deque()
        # The robot is stationary at startup, so its zero pose is known without delay.
        self.latest = self._report(time_s, np.zeros(3), np.zeros(3))
        self.next_sample_s = time_s + self._period()

    def _period(self):
        return 0. if self.settings.rate_hz == 0 else 1. / self.settings.rate_hz

    def _true_pose(self, data):
        return np.array([data.qpos[i] for i in self.qpos], dtype=float)

    def _relative(self, pose):
        """True pose relative to the startup pose, in the startup frame."""
        xy = _rotation(self.origin[2]).T @ (pose[:2] - self.origin[:2])
        return np.r_[xy, pose[2] - self.origin[2]]

    def _report(self, time_s, pose, body_velocity):
        self.sequence += 1
        return dict(sequence=self.sequence, timestamp_s=float(time_s), received_s=float(time_s),
                    odom=[float(x) for x in pose], body_velocity=[float(x) for x in body_velocity])

    def sample(self, data, time_s):
        """Integrate one physics step and publish or deliver reports due at time_s."""
        settings = self.settings
        ideal = self._relative(self._true_pose(data))
        if settings.ideal:
            self.pose = ideal
        else:
            # Wheel odometry integrates body-frame increments, so a scale error
            # in distance or heading accumulates as drift along the path.
            delta = ideal - self.previous
            body = _rotation(self.previous[2]).T @ delta[:2]
            yaw_step = settings.yaw_scale * delta[2]
            self.pose[:2] += _rotation(self.pose[2] + .5 * yaw_step) @ (settings.xy_scale * body)
            self.pose[2] += yaw_step
        self.previous = ideal
        if time_s + 1e-12 >= self.next_sample_s:
            yaw = float(data.qpos[self.qpos[2]])
            world_velocity = np.array([data.qvel[i] for i in self.dofs], dtype=float)
            body_velocity = np.r_[_rotation(yaw).T @ world_velocity[:2] * settings.xy_scale,
                                  world_velocity[2] * settings.yaw_scale]
            noise = np.r_[self.rng.normal(0., settings.xy_noise_m, 2) if settings.xy_noise_m else np.zeros(2),
                          self.rng.normal(0., settings.yaw_noise_rad) if settings.yaw_noise_rad else 0.]
            self.pending.append(self._report(time_s, self.pose + noise, body_velocity))
            self.next_sample_s = max(self.next_sample_s + self._period(), time_s) if self._period() else time_s
        while self.pending and self.pending[0]['timestamp_s'] + settings.delay_s <= time_s + 1e-12:
            report = self.pending.popleft()
            report['received_s'] = float(time_s)
            self.latest = report

    def read(self):
        return dict(self.latest, odom=list(self.latest['odom']), body_velocity=list(self.latest['body_velocity']))

    def metadata(self):
        return dict(asdict(self.settings), convention='startup-relative planar pose, unwrapped yaw; body velocity',
                    hardware_measured=False)
