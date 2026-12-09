"""Hand trajectories: pose, velocity and acceleration of each hand as functions of time.

All quantities are in the odometry frame (in simulation, the world frame, which coincides with it at
startup): positions in metres, rotations as 3x3 matrices, velocities and accelerations in world axes.
``HandSample.body_twist()`` converts to the pad-centre body twist the whole-body adapter's ``track()`` takes.

Two kinds of trajectory:
- ``SegmentTrajectory``: timed segments per hand (hold, line, circle with optional drift, path), from a YAML
  file or dict. Positions are relative to each hand's start unless ``frame: world``. Derivatives are
  analytic and every segment starts and ends at rest, so segments join with continuous velocity and
  acceleration.
- ``FunctionTrajectory``: wraps any ``pose(t) -> {side: (position, rotation)}`` function (for example
  ``wiping.path.wipe_lap``) and differentiates it numerically.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pinocchio as pin
import yaml
from scipy.interpolate import CubicSpline

SIDES = ("left", "right")


@dataclass(frozen=True)
class HandSample:
    position: np.ndarray
    rotation: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    linear_acceleration: np.ndarray
    angular_acceleration: np.ndarray

    @property
    def pose(self):
        return self.position, self.rotation

    def body_twist(self):
        """[linear, angular] velocity in the hand's own frame, as UMIPinkIK.track() expects."""
        return np.r_[self.rotation.T @ self.linear_velocity, self.rotation.T @ self.angular_velocity]

    def body_acceleration(self):
        """Time derivative of body_twist()."""
        linear, angular = self.rotation.T @ self.linear_velocity, self.rotation.T @ self.angular_velocity
        return np.r_[self.rotation.T @ self.linear_acceleration - np.cross(angular, linear),
                     self.rotation.T @ self.angular_acceleration]


def _static(position, rotation):
    zero = np.zeros(3)
    return HandSample(np.asarray(position, float), np.asarray(rotation, float), zero, zero, zero, zero)


class Trajectory:
    duration: float

    def sample(self, t):
        """{side: HandSample} at time t; held at the end pose after the duration."""
        raise NotImplementedError

    def poses(self, t):
        return {side: s.pose for side, s in self.sample(t).items()}


# --------------------------------------------------------------------------- time profiles
def quintic(x):
    """Smoothstep with zero velocity and acceleration at both ends: s, ds/dx, d2s/dx2."""
    x = float(np.clip(x, 0., 1.))
    return (x ** 3 * (x * (6 * x - 15) + 10), 30 * x ** 2 * (x - 1) ** 2, 60 * x * (2 * x - 1) * (x - 1))


def ramped(t, duration, ramp):
    """Progress 0 -> 1 at constant speed except smooth quintic ramps at both ends: s, ds/dt, d2s/dt2."""
    if duration <= 0:
        return 1., 0., 0.
    r = min(max(ramp, 1e-9), duration / 2)
    total = duration - r
    t = float(np.clip(t, 0., duration))

    def ramp_area(x):   # integral of quintic(u) du from 0 to x, for x in [0, 1]
        return x ** 6 - 3 * x ** 5 + 2.5 * x ** 4

    if t < r:
        w, dw = quintic(t / r)[0], quintic(t / r)[1] / r
        area = r * ramp_area(t / r)
    elif t > duration - r:
        x = (duration - t) / r
        w, dw = quintic(x)[0], -quintic(x)[1] / r
        area = total - r * ramp_area(x)
    else:
        w, dw = 1., 0.
        area = r / 2 + (t - r)
    return area / total, w / total, dw / total


def _rotation(axis, angle):
    axis = np.asarray(axis, float)
    return pin.exp3(axis / np.linalg.norm(axis) * angle)


# --------------------------------------------------------------------------- segments
class _Segment:
    def __init__(self, spec, position, rotation, origin, frame):
        self.duration = float(spec.get("duration", 0.))
        if not np.isfinite(self.duration) or self.duration < 0:
            raise ValueError(f"Segment duration must be finite and non-negative: {spec}")
        self.p0, self.R0 = np.asarray(position, float), np.asarray(rotation, float)
        self.origin, self.frame = origin, frame

    def end(self):
        sample = self.at(self.duration)
        return sample.position, sample.rotation

    def _point(self, value):
        value = np.asarray(value, float)
        return value if self.frame == "world" else self.origin + value


class _Hold(_Segment):
    def at(self, t):
        return _static(self.p0, self.R0)


class _Line(_Segment):
    """Straight move with optional rotation about a world axis; quintic in time."""

    def __init__(self, spec, *args):
        super().__init__(spec, *args)
        if ("to" in spec) == ("by" in spec):
            raise ValueError(f"A line needs exactly one of 'to' or 'by': {spec}")
        self.delta = (self._point(spec["to"]) - self.p0) if "to" in spec else np.asarray(spec["by"], float)
        rotate = spec.get("rotate")
        self.axis = np.asarray(rotate["axis"], float) / np.linalg.norm(rotate["axis"]) if rotate else np.r_[0., 0., 1.]
        self.angle = np.radians(float(rotate["angle_deg"])) if rotate else 0.
        if self.duration <= 0:
            raise ValueError(f"A line needs a positive duration: {spec}")

    def at(self, t):
        s, ds, dds = quintic(t / self.duration)
        ds, dds = ds / self.duration, dds / self.duration ** 2
        rotation = _rotation(self.axis, s * self.angle) @ self.R0 if self.angle else self.R0
        return HandSample(self.p0 + s * self.delta, rotation, ds * self.delta, ds * self.angle * self.axis,
                          dds * self.delta, dds * self.angle * self.axis)


class _Circle(_Segment):
    """Circles starting and ending at the current point, optionally drifting by 'drift' over the segment.

    The center is 'radius' from the start, in direction 'toward' (default: perpendicular to 'normal').
    Speed ramps up and down over 'ramp' seconds at each end.
    """

    def __init__(self, spec, *args):
        super().__init__(spec, *args)
        self.radius = float(spec["radius"])
        self.turns = float(spec.get("turns", 1.))
        self.ramp = float(spec.get("ramp", 1.))
        self.drift = np.asarray(spec.get("drift", [0., 0., 0.]), float)
        normal = np.asarray(spec.get("normal", [0., 0., 1.]), float)
        normal = normal / np.linalg.norm(normal)
        toward = np.asarray(spec.get("toward", np.cross(normal, [1., 0., 0.]) if abs(normal[0]) < .9
                                     else np.cross(normal, [0., 1., 0.])), float)
        toward = toward - normal * (normal @ toward)
        if self.radius <= 0 or self.duration <= 0 or np.linalg.norm(toward) < 1e-9:
            raise ValueError(f"A circle needs a positive radius and duration, and 'toward' off the normal: {spec}")
        self.e1 = -toward / np.linalg.norm(toward)          # from the center to the start point
        self.e2 = np.cross(normal, self.e1)
        self.center = self.p0 - self.radius * self.e1

    def at(self, t):
        s, ds, dds = ramped(t, self.duration, self.ramp)
        phi, dphi, ddphi = 2 * np.pi * self.turns * np.array([s, ds, dds])
        radial, tangent = np.cos(phi) * self.e1 + np.sin(phi) * self.e2, -np.sin(phi) * self.e1 + np.cos(phi) * self.e2
        position = self.center + self.radius * radial + s * self.drift
        velocity = self.radius * dphi * tangent + ds * self.drift
        acceleration = self.radius * (ddphi * tangent - dphi ** 2 * radial) + dds * self.drift
        zero = np.zeros(3)
        return HandSample(position, self.R0, velocity, zero, acceleration, zero)


class _Path(_Segment):
    """A smooth curve through 'points' (offsets from the start; a first point of [0, 0, 0] is added if missing).

    Constant speed along the curve except quintic ramps over 'ramp' seconds at each end. 'progress' (optional, one
    increasing value per point) says how far along the motion each point is reached, so two paths with the same
    progress stay in step (a hand weaving along a line and the base following the line's smooth centre).
    Without it, progress is the distance along the points.
    """

    def __init__(self, spec, *args):
        super().__init__(spec, *args)
        points = np.asarray(spec["points"], float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            raise ValueError(f"A path needs at least two [x, y, z] points: {spec}")
        if np.linalg.norm(points[0]) > 1e-9:
            points = np.vstack([np.zeros(3), points])
            progress = None if "progress" not in spec else np.r_[0., spec["progress"]]
        else:
            progress = None if "progress" not in spec else np.asarray(spec["progress"], float)
        if progress is None:
            progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        progress = np.asarray(progress, float)
        if len(progress) != len(points) or progress[-1] <= 0 or np.any(np.diff(progress) <= 0):
            raise ValueError("A path's progress must increase, one value per point")
        if self.duration <= 0:
            raise ValueError(f"A path needs a positive duration: {spec}")
        self.ramp = float(spec.get("ramp", 1.))
        self.span = float(progress[-1])
        self.curve = CubicSpline(progress, points, bc_type="natural")

    def at(self, t):
        s, ds, dds = ramped(t, self.duration, self.ramp)
        q, dq, ddq = s * self.span, ds * self.span, dds * self.span
        slope, bend = self.curve(q, 1), self.curve(q, 2)
        zero = np.zeros(3)
        return HandSample(self.p0 + self.curve(q), self.R0, slope * dq, zero, bend * dq ** 2 + slope * ddq, zero)


SEGMENT_TYPES = {"hold": _Hold, "line": _Line, "circle": _Circle, "path": _Path}


class _HandPath:
    def __init__(self, specs, start, frame):
        position, rotation = start
        self.start = _static(position, rotation)
        self.segments, self.starts = [], []
        clock = 0.
        for spec in specs:
            kind = spec.get("type")
            if kind not in SEGMENT_TYPES:
                raise ValueError(f"Unknown segment type {kind!r}; use one of {sorted(SEGMENT_TYPES)}")
            segment = SEGMENT_TYPES[kind](spec, position, rotation, np.asarray(start[0], float), frame)
            self.segments.append(segment)
            self.starts.append(clock)
            clock += segment.duration
            position, rotation = segment.end()
        self.duration = clock
        self.end = _static(position, rotation)

    def at(self, t):
        for start, segment in zip(reversed(self.starts), reversed(self.segments)):
            if t >= start:
                return segment.at(t - start) if t - start <= segment.duration else self.end
        return self.start


def _follow(leader, leader_start, follower_start):
    """Follower moves rigidly with the leader, keeping its starting offset."""
    turn = leader.rotation @ leader_start.rotation.T
    arm = turn @ (follower_start.position - leader_start.position)
    w, alpha = leader.angular_velocity, leader.angular_acceleration
    return HandSample(leader.position + arm, turn @ follower_start.rotation,
                      leader.linear_velocity + np.cross(w, arm), w,
                      leader.linear_acceleration + np.cross(alpha, arm) + np.cross(w, np.cross(w, arm)), alpha)


class SegmentTrajectory(Trajectory):
    def __init__(self, spec, start):
        """spec: the 'hands' mapping (side -> list of segments, or 'hold', or {'follow': side});
        start: {side: (position, rotation)} at t = 0."""
        frame = spec.get("frame", "start")
        if frame not in ("start", "world"):
            raise ValueError("frame must be 'start' (relative to each hand's start) or 'world'")
        hands = spec["hands"]
        unknown = set(hands) - set(SIDES)
        if unknown:
            raise ValueError(f"Unknown hands {sorted(unknown)}; use left and right")
        self.start = {side: _static(*start[side]) for side in SIDES}
        self.paths, self.followers = {}, {}
        for side in SIDES:
            entry = hands.get(side, "hold")
            if isinstance(entry, dict) and "follow" in entry:
                if entry["follow"] not in SIDES or entry["follow"] == side:
                    raise ValueError(f"{side} hand can only follow the other hand")
                self.followers[side] = entry["follow"]
            else:
                self.paths[side] = _HandPath([] if entry == "hold" else entry, start[side], frame)
        if any(leader in self.followers for leader in self.followers.values()):
            raise ValueError("A followed hand must have its own segments")
        self.duration = max(path.duration for path in self.paths.values())

    def sample(self, t):
        samples = {side: path.at(t) for side, path in self.paths.items()}
        for side, leader in self.followers.items():
            samples[side] = _follow(samples[leader], self.start[leader], self.start[side])
        return samples


class FunctionTrajectory(Trajectory):
    """Wraps pose(t) -> {side: (position, rotation)}; derivatives by central differences."""

    def __init__(self, pose, duration, step_s=5e-3):
        self.pose, self.duration, self.h = pose, float(duration), float(step_s)

    def __getattr__(self, name):   # pass through extras such as wipe_lap's stroke_frame
        return getattr(self.__dict__["pose"], name)

    def sample(self, t):
        h = self.h
        before, now, after = (self.pose(min(max(x, 0.), self.duration)) for x in (t - h, t, t + h))
        samples = {}
        for side, (p, R) in now.items():
            p, R = np.asarray(p, float), np.asarray(R, float)
            (pb, Rb), (pa, Ra) = before[side], after[side]
            back, ahead = pin.log3(R.T @ np.asarray(Rb, float)), pin.log3(R.T @ np.asarray(Ra, float))
            samples[side] = HandSample(p, R, (np.asarray(pa) - np.asarray(pb)) / (2 * h), R @ (ahead - back) / (2 * h),
                                       (np.asarray(pa) - 2 * p + np.asarray(pb)) / h ** 2, R @ (ahead + back) / h ** 2)
        return samples


def trajectory_from_spec(spec, start, table_path=None, base_xy_yaw=None):
    """Build a trajectory from a parsed YAML document. start: {side: (position, rotation)}.

    Either 'hands' (segments) or 'source: wipe_lap' with optional 'wipe_lap:' keyword arguments.
    base_xy_yaw: the base's odometry pose, so a wiping lap starts on the table side the robot faces.
    """
    source = spec.get("source", "segments")
    if source == "segments":
        return SegmentTrajectory(spec, start)
    if source == "wipe_lap":
        from ..wiping.path import wipe_lap
        from ..wiping.table import TABLE_CONFIG
        pose, duration = wipe_lap(dict(start), table_path or TABLE_CONFIG, base_xy_yaw=base_xy_yaw,
                                  **spec.get("wipe_lap", {}))
        return FunctionTrajectory(pose, duration)
    raise ValueError(f"Unknown trajectory source {source!r}; use 'segments' or 'wipe_lap'")


def load_trajectory(path, start, table_path=None):
    """Returns (trajectory, document) from a YAML trajectory file."""
    document = yaml.safe_load(Path(path).read_text())
    return trajectory_from_spec(document, start, table_path), document
