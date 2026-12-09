import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import dirt_map  # noqa: E402
import make_trace_plan as T  # noqa: E402
import reach  # noqa: E402
from hexfellow_deploy.trajectory import trajectory_from_spec  # noqa: E402

VIEW = dict(corner=[1., 0.], right=[0., -1.], inward=[1., 0.], tag_size=.1,
            table=[[1., 0.], [1., -.9], [1.6, -.9], [1.6, 0.]],
            tags=[[0, 1.05, -.05], [1, 1.05, -.85], [2, 1.55, -.85], [3, 1.55, -.05]])


def squiggle_uv():
    u = np.linspace(.15, .7, 200)
    return np.c_[u, .25 + .06 * np.sin(u * 12)]


def evidence(folder, lines, erase=None):
    """A synthetic camera frame of the sheet (white, four black tags, dark lines) seen at an angle, and its detections."""
    folder.mkdir(parents=True)
    px_per_m = 1000
    sheet = np.full((650, 950, 3), 235, np.uint8)
    to_px = lambda p: np.round(np.asarray(p) * px_per_m + 25).astype(np.int32)
    tags_uv = {t[0]: ((VIEW['corner'][1] - t[2]), t[1] - VIEW['corner'][0]) for t in VIEW['tags']}
    for center in tags_uv.values():
        half = .05
        cv2.rectangle(sheet, tuple(to_px([center[0] - half, center[1] - half])), tuple(to_px([center[0] + half, center[1] + half])), (0, 0, 0), -1)
    for line in lines:
        cv2.polylines(sheet, [to_px(line)], False, (30, 30, 30), 4)
    for line in (erase or []):
        cv2.polylines(sheet, [to_px(line)], False, (235, 235, 235), 14)
    H = np.array([[.9, .12, 150.], [.03, .8, 90.], [.0002, .0004, 1.]])
    frame = cv2.warpPerspective(sheet, H, (1280, 720), borderValue=(120, 120, 120))
    cv2.imwrite(str(folder / 'frame.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    tags = []
    for i, (u, v) in tags_uv.items():
        corners = to_px([[u - .05, v + .05], [u + .05, v + .05], [u + .05, v - .05], [u - .05, v - .05]]).astype(np.float32)
        tags.append(dict(id=i, corners_px=cv2.perspectiveTransform(corners[None], H)[0].tolist()))
    (folder / 'detections.json').write_text(json.dumps(dict(kept_ids=[0, 1, 2, 3], frames=[dict(t_s=0., tags=tags)])))


def test_squiggle_is_found_on_the_sheet_in_sheet_coordinates(tmp_path):
    truth = squiggle_uv()
    evidence(tmp_path / 'e', [truth])
    found = dirt_map.marks_from_evidence(tmp_path / 'e', VIEW)
    assert found['registration_mm'] < 3
    line = dirt_map.squiggle(found['mask'], found['u0'], found['v0'])
    assert len(line) > 100
    nearest = [np.min(np.linalg.norm(truth - p, axis=1)) for p in line]
    assert np.mean(nearest) < .004 and np.max(nearest) < .012     # within 4 mm on average, 12 mm worst
    assert abs(np.ptp(line[:, 0]) - np.ptp(truth[:, 0])) < .02


def test_tags_are_never_marks(tmp_path):
    evidence(tmp_path / 'e', [])
    assert not dirt_map.marks_from_evidence(tmp_path / 'e', VIEW)['mask'].any()


def test_cleared_percentage_after_erasing_part_of_the_line(tmp_path):
    truth = squiggle_uv()
    evidence(tmp_path / 'before', [truth])
    evidence(tmp_path / 'after', [truth], erase=[truth[:120]])       # 60% of the line wiped away
    before = dirt_map.marks_from_evidence(tmp_path / 'before', VIEW)
    after = dirt_map.marks_from_evidence(tmp_path / 'after', VIEW)
    roi = np.ones_like(before['mask'])
    result = dirt_map.cleared(before['mask'], after['mask'], roi)
    assert 52 < result['cleared_pct'] < 68 and 52 < result['cleared_length_pct'] < 68
    untouched = dirt_map.cleared(before['mask'], before['mask'], roi)
    assert untouched['cleared_pct'] == 0.
    assert dirt_map.cleared(before['mask'], np.zeros_like(before['mask']), roi)['cleared_pct'] == 100.


def test_reach_is_solid_near_the_base_and_cut_by_the_leg_and_the_far_limit():
    film = [[0., 0.], [.9, 0.], [.9, .6], [0., .6]]
    info = reach.reach_mask(film, leg_u_m=.8)
    inside = reach.contains(info, [[.3, .2], [.3, .58], [.89, .2], [.3, .45], [.3, .30]])
    assert list(inside) == [True, False, False, False, True]
    assert reach.polygons(info)


def test_line_is_trimmed_to_what_can_be_reached_and_what_the_base_can_slide():
    info = reach.reach_mask([[0., 0.], [.9, 0.], [.9, .6], [0., .6]], leg_u_m=.8)
    line = np.c_[np.linspace(.1, .88, 200), np.full(200, .2)]
    kept, left_out = T.longest_inside(line, info)
    assert kept[:, 0].max() < .85 and left_out > .03
    assert np.ptp(T.longest_within_span(line, .30)[:, 0]) <= .30 + 1e-9


@pytest.mark.parametrize('shape', ['v', 'circle', 'line'])
def test_trace_plan_follows_the_line_within_the_arm_reach_and_comes_home(shape):
    line = np.c_[np.linspace(.2, .6, 150), .2 + .05 * np.sin(np.linspace(0, 8, 150))]
    view = dict(VIEW, area=[[1, 0], [1, -.7], [1.5, -.7], [1.5, 0]])
    document = T.build_trace(line, view, gap_m=.35, corner_right_m=-.3, yaw_rad=0., leg_u_m=.8, shape=shape)
    labels = [s[0] for s in document['stages']]
    assert labels[2].startswith('Wipe') and labels[-1].startswith('Return')
    z = (np.zeros(3), np.eye(3))
    right = {'right': (np.array([.5059, -.2453, .94337]), np.eye(3)), 'left': z}
    hand = trajectory_from_spec({'frame': 'start', 'hands': {'right': document['hands']['right'], 'left': 'hold'}}, right)
    base = trajectory_from_spec({'frame': 'start', 'hands': {'right': document['base'], 'left': 'hold'}}, {'right': z, 'left': z})
    start, end = document['stages'][2][1:]
    nominal = np.array([.5659, -.2453])
    deviations, accel = [], []
    for t in np.arange(start, end, .05):
        h, b = hand.sample(t)['right'], base.sample(t)['right']
        deviations.append(np.linalg.norm(h.position[:2] - b.position[:2] - nominal))
        accel.append(np.linalg.norm(h.linear_acceleration))
    assert max(deviations) <= reach.ARM_REACH_M + 1e-6
    assert max(accel) < .25
    assert np.allclose(base.sample(base.duration)['right'].position, 0, atol=1e-6)    # back at the start


def test_no_fallback_when_there_is_no_line():
    with pytest.raises(ValueError):
        T.build_trace(np.zeros((3, 2)), VIEW, .35, 0., 0.)
