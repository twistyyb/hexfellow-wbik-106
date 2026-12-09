"""Correct wheel odometry for slip with the table pose the head camera sees during a run.

Odometry can't see wheel slip, so a base that slips toward the table still reports the planned path.
scripts/track_table.py writes the table pose it sees in the base frame, with the image's monotonic time, to
a JSON file. Each sighting, put into the odometry frame with odometry at the image's time, should stay where
the first sightings put it; the difference is the slip. The IK then gets the corrected base pose
C * odometry, so the hand path and keep-out (both in the odometry frame) stay put relative to the real table.
C is low-passed, rate-limited, and sightings that imply more than max_correction are ignored.
"""
import json
import math
import time
from bisect import bisect_left
from collections import deque
from pathlib import Path

import numpy as np


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]])


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]])


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class TableAnchoredBaseEstimate:
    def __init__(self, inner, file, time_constant_s=2., max_rate_m_s=.01, max_rate_deg_s=1., max_correction_m=.10,
                 max_correction_deg=5., reference_sightings=5, max_residual_m=.03, poll_s=.1, history_s=3.,
                 log=True):
        self.inner, self.file = inner, Path(file)
        self.time_constant_s, self.poll_s = time_constant_s, poll_s
        self.max_rate = np.array([max_rate_m_s, math.radians(max_rate_deg_s)])
        self.max_correction = np.array([max_correction_m, math.radians(max_correction_deg)])
        self.reference_sightings, self.max_residual_m, self.history_s = reference_sightings, max_residual_m, history_s
        self.log = self.file.with_name(self.file.stem + '_applied.jsonl') if log else None
        self.odometry = deque()                 # (report time, odometry pose)
        self.reference_samples = []
        self.reference = None                   # table pose in the odometry frame before any slip
        self.target = np.zeros(3)               # latest measured correction
        self.correction = np.zeros(3)           # applied correction C
        self.last_time_s = self.last_poll_s = None
        self.last_sighting_time_s = None
        self.counts = dict(used=0, too_large=0, poor_fit=0, no_odometry=0)

    def record_command(self, time_s, velocity_world):
        record = getattr(self.inner, 'record_command', None)
        if record is not None:
            record(time_s, self._rotate(velocity_world, -self.correction[2]))

    def __call__(self, report, control_timestamp_s):
        # The IK rejects a base state that changes while its odometry timestamp repeats, so the correction
        # only moves when a new odometry report arrives.
        stamp = float(report['timestamp_s'])
        if self.odometry and stamp <= self.odometry[-1][0]:
            return self.last_output[0].copy(), self.last_output[1].copy()
        self.odometry.append((stamp, np.asarray(report['odom'], dtype=float)))
        while self.odometry[0][0] < stamp - self.history_s:
            self.odometry.popleft()
        if self.last_poll_s is None or control_timestamp_s - self.last_poll_s >= self.poll_s:
            self.last_poll_s = control_timestamp_s
            self._read_sighting()
        self._filter(control_timestamp_s)
        pose, velocity = self.inner(report, control_timestamp_s)
        self.last_output = compose(self.correction, pose), self._rotate(velocity, self.correction[2])
        return self.last_output[0].copy(), self.last_output[1].copy()

    def status(self):
        return dict(correction=[round(float(v), 4) for v in self.correction],
                    target=[round(float(v), 4) for v in self.target], anchored=self.reference is not None,
                    **self.counts)

    @staticmethod
    def _rotate(velocity, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        v = np.asarray(velocity, dtype=float)
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])

    def _odometry_at(self, time_s):
        times = [t for t, _ in self.odometry]
        if not times or time_s < times[0] or time_s > times[-1] + .05:
            return None
        i = bisect_left(times, time_s)
        if i == 0 or i == len(times):
            return self.odometry[min(i, len(times) - 1)][1]
        (t0, p0), (t1, p1) = self.odometry[i - 1], self.odometry[i]
        return p0 + (p1 - p0) * (time_s - t0) / (t1 - t0)

    def _read_sighting(self):
        try:
            sighting = json.loads(self.file.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return
        if sighting['time_s'] == self.last_sighting_time_s:
            return
        self.last_sighting_time_s = sighting['time_s']
        if sighting['fit_residual_m'] > self.max_residual_m or len(sighting['markers']) < 2:
            self.counts['poor_fit'] += 1
            return
        odometry = self._odometry_at(sighting['time_s'])
        if odometry is None:
            self.counts['no_odometry'] += 1
            return
        table = compose(odometry, np.asarray(sighting['table_in_base_xyyaw'], dtype=float))
        if self.reference is None:
            self.reference_samples.append(table)
            if len(self.reference_samples) == self.reference_sightings:
                samples = np.array(self.reference_samples)
                self.reference = np.r_[samples[:, :2].mean(0),
                                       math.atan2(np.sin(samples[:, 2]).mean(), np.cos(samples[:, 2]).mean())]
            self._write_log(sighting, table, None)
            return
        target = compose(self.reference, inverse(table))
        target[2] = wrap(target[2])
        if np.linalg.norm(target[:2]) > self.max_correction[0] or abs(target[2]) > self.max_correction[1]:
            self.counts['too_large'] += 1
            self._write_log(sighting, table, target, ignored=True)
            return
        self.counts['used'] += 1
        self.target = target
        self._write_log(sighting, table, target)

    def _filter(self, now_s):
        dt = 0. if self.last_time_s is None else max(now_s - self.last_time_s, 0.)
        self.last_time_s = now_s
        step = (self.target - self.correction) * min(dt / self.time_constant_s, 1.)
        linear = np.linalg.norm(step[:2])
        if linear > self.max_rate[0] * dt:
            step[:2] *= self.max_rate[0] * dt / linear
        step[2] = np.clip(step[2], -self.max_rate[1] * dt, self.max_rate[1] * dt)
        self.correction = self.correction + step

    def _write_log(self, sighting, table, target, ignored=False):
        if self.log is None:
            return
        entry = dict(time_s=sighting['time_s'], wall_s=time.time(), table_in_odometry=table.tolist(),
                     target=None if target is None else target.tolist(), correction=self.correction.tolist(),
                     ignored=ignored)
        with self.log.open('a') as f:
            f.write(json.dumps(entry) + '\n')
