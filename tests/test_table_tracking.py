import json
import math

import numpy as np

from hexfellow_deploy.control.table_tracking import TableAnchoredBaseEstimate, compose, inverse
from hexfellow_deploy.control.whole_body_ik import passthrough_base_estimate

TABLE = np.array([1.1, 0.2, 0.05])


def slipping_run(tmp_path, seconds=15., slip=(0., .004, math.radians(.2)), jump_at_s=None):
    """Base drives sideways; from 2 s on it also slips, which odometry doesn't see. The camera sees the truth."""
    sightings = tmp_path / 'table_seen.json'
    estimate = TableAnchoredBaseEstimate(passthrough_base_estimate, sightings, log=False)
    errors = []
    for i in range(int(seconds * 100)):
        t = i / 100
        odometry = np.array([0., .03 * t, 0.])
        true = odometry + np.asarray(slip) * max(t - 2., 0.)
        if i % 10 == 0:
            seen = compose(inverse(true), TABLE)
            if jump_at_s is not None and abs(t - jump_at_s) < 1e-9:
                seen = seen + [.3, 0., 0.]
            sightings.write_text(json.dumps(dict(time_s=t, table_in_base_xyyaw=seen.tolist(), markers=[0, 1],
                                                 fit_residual_m=.005)))
        pose, _ = estimate(dict(timestamp_s=t, received_s=t, odom=odometry.tolist(), body_velocity=[0., .03, 0.]), t)
        errors.append((np.linalg.norm(pose[:2] - true[:2]), abs(pose[2] - true[2]),
                       np.linalg.norm(odometry[:2] - true[:2])))
    return estimate, np.array(errors)


def test_slip_is_corrected(tmp_path):
    estimate, errors = slipping_run(tmp_path)
    corrected, yaw, uncorrected = errors[-1]
    assert uncorrected > .05
    assert corrected < .012 and yaw < math.radians(.5)
    assert estimate.status()['anchored'] and estimate.status()['used'] > 100


def test_implausible_sighting_is_ignored(tmp_path):
    estimate, errors = slipping_run(tmp_path, slip=(0., 0., 0.), jump_at_s=8.)
    assert estimate.status()['too_large'] == 1
    assert errors[:, 0].max() < 1e-6


def test_commands_go_back_to_odometry_frame(tmp_path):
    recorded = []

    class Inner:
        def __call__(self, report, now):
            return np.asarray(report['odom'], dtype=float), np.zeros(3)

        def record_command(self, time_s, velocity_world):
            recorded.append(velocity_world)

    estimate = TableAnchoredBaseEstimate(Inner(), tmp_path / 'none.json', log=False)
    estimate.correction = np.array([0., 0., math.pi / 2])
    estimate.record_command(0., [1., 0., .1])
    assert np.allclose(recorded[0], [0., -1., .1])


def test_repeated_odometry_report_gives_identical_pose(tmp_path):
    estimate, _ = slipping_run(tmp_path, seconds=6.)
    estimate.target = np.array([.05, 0., 0.])
    report = dict(timestamp_s=100., received_s=100., odom=[0., 0., 0.], body_velocity=[0., 0., 0.])
    first = estimate(report, 100.)
    later = estimate(report, 100.5)
    assert np.array_equal(first[0], later[0]) and np.array_equal(first[1], later[1])
