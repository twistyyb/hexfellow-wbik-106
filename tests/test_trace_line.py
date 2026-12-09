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
    assert max(deviations) <= reach.ARM_REACH_M + (.02 if shape == 'circle' else 1e-6)
    assert max(accel) < .55
    assert np.allclose(base.sample(base.duration)['right'].position, 0, atol=1e-6)    # back at the start


def test_no_fallback_when_there_is_no_line():
    with pytest.raises(ValueError):
        T.build_trace(np.zeros((3, 2)), VIEW, .35, 0., 0.)


def test_circles_are_centred_on_the_line_with_the_asked_radius_and_advance():
    centre = T.resample(np.c_[np.linspace(.2, .6, 200), np.full(200, .3)])
    hand, along, turns = T.circle_weave(centre, .064, .03)
    assert turns == pytest.approx(.4 / .03, rel=.02)
    mid = hand - np.c_[np.interp(along, np.arange(len(centre)) * T.STEP_M, centre[:, 0]), np.full(len(hand), .3)]
    assert np.allclose(np.linalg.norm(mid, axis=1), .064, atol=1e-6)
    one_turn = (along >= .1) & (along < .13)
    assert np.allclose(hand[one_turn].mean(axis=0)[1], .3, atol=.003)


def test_circle_plan_runs_one_turn_per_circle_time_and_stays_in_reach():
    line = np.c_[np.linspace(.2, .5, 150), .25 + .03 * np.sin(np.linspace(0, 6, 150))]
    view = dict(VIEW, area=[[1, 0], [1, -.7], [1.5, -.7], [1.5, 0]])
    document = T.build_trace(line, view, gap_m=.35, corner_right_m=-.3, yaw_rad=0., leg_u_m=.8, shape='circle')
    plan = document['plan']
    assert plan['strokes_per_s'] == pytest.approx(1 / 3.6, abs=.01)
    wipe = [s for s in document['stages'] if s[0].startswith('Wipe')][0]
    assert wipe[2] - wipe[1] == pytest.approx(plan['line_m'] / .022 * 3.6, rel=.05)


def test_approach_plan_only_drives_toward_the_table_and_keeps_the_arms_up():
    document = T.build_approach(VIEW, gap_m=.5, yaw_rad=0., standoff_m=.38)
    assert len(document['stages']) == 1 and not document.get('park')
    z = (np.zeros(3), np.eye(3))
    base = trajectory_from_spec({'frame': 'start', 'hands': {'right': document['base'], 'left': 'hold'}}, {'right': z, 'left': z})
    assert np.allclose(base.sample(base.duration)['right'].position[:2], [.12, 0], atol=1e-6)
    with pytest.raises(ValueError):
        T.build_approach(VIEW, .5, 0., .2)


def test_overlay_draws_the_planned_line_on_the_real_frame(tmp_path):
    truth = squiggle_uv()
    evidence(tmp_path / 'e', [truth])
    found = dirt_map.marks_from_evidence(tmp_path / 'e', VIEW)
    frame = dirt_map.overlay_on_frame(tmp_path / 'e', found['H'], [(truth, (0, 0, 255), 3)], tmp_path / 'plan_overlay.jpg')
    assert (tmp_path / 'plan_overlay.jpg').exists()
    red = (frame[..., 2] > 200) & (frame[..., 1] < 80) & (frame[..., 0] < 80)
    assert red.sum() > 300


def test_plan_returns_to_the_given_home_pose_not_the_plan_start():
    line = np.c_[np.linspace(.2, .5, 150), .25 + .03 * np.sin(np.linspace(0, 6, 150))]
    view = dict(VIEW, area=[[1, 0], [1, -.7], [1.5, -.7], [1.5, 0]])
    home = (-.13, .02, .03)
    document = T.build_trace(line, view, gap_m=.40, corner_right_m=-.3, yaw_rad=.01, leg_u_m=.8, shape='circle', home=home)
    assert document['stages'][-1][0].startswith('Return to the very first start')
    z = (np.zeros(3), np.eye(3))
    start = np.array([.5059, -.2453, .94337])
    hand = trajectory_from_spec({'frame': 'start', 'hands': {'right': document['hands']['right'], 'left': 'hold'}}, {'right': (start, np.eye(3)), 'left': z})
    base = trajectory_from_spec({'frame': 'start', 'hands': {'right': document['base'], 'left': 'hold'}}, {'right': z, 'left': z})
    assert np.allclose(base.sample(base.duration)['right'].position[:2], home[:2], atol=1e-6)
    carry = np.array(__import__('make_wipe_area').CARRY_POSE[:2], float)
    c, s = np.cos(home[2]), np.sin(home[2])
    turned = np.array([c * carry[0] - s * carry[1], s * carry[0] + c * carry[1]])
    final = hand.sample(hand.duration)['right']
    assert np.allclose(final.position[:2], start[:2] + home[:2] + turned - carry, atol=1e-4)
    yaw = np.arctan2(final.rotation[1, 0], final.rotation[0, 0])
    assert yaw == pytest.approx(home[2], abs=1e-3) and abs(final.rotation[2, 0]) < 1e-3     # upright again, facing home


def sheet_reach():
    return reach.reach_mask(reach.to_uv(VIEW, VIEW['table']), None, .11)


def test_rectangle_bounds_everything_reachable_with_a_margin():
    ink = np.array([[.2, .1], [.45, .12], [.3, .3], [.25, .28]])
    u_lo, u_hi, v_lo, v_hi, inside, outside = T.ink_rectangle(ink, sheet_reach(), .08, None)
    assert (u_lo, u_hi, v_lo, v_hi) == pytest.approx((.18, .47, .08, .32))
    assert (inside, outside) == (4, 0)


def test_rectangle_leaves_unreachable_marks_alone_and_stops_before_tags():
    ink = np.array([[.2, .1], [.4, .2], [.5, .9]])                 # the last one is far past the reach
    *box, inside, outside = T.ink_rectangle(ink, sheet_reach(), .08, None)
    assert box[3] < .4 and (inside, outside) == (2, 1)
    tag_uv = reach.to_uv(VIEW, [[1.05, -.05]])                      # a tag in the near left corner of the sheet
    ink = np.array([[.02, .02], [.4, .2], [.45, .25]])
    u_lo, u_hi, v_lo, v_hi, inside, outside = T.ink_rectangle(ink, sheet_reach(), .08, None, tags_uv=tag_uv)
    keep = .05 + .03
    assert not (u_lo < tag_uv[0, 0] + keep and v_lo < tag_uv[0, 1] + keep)       # clear of the tag
    assert inside == 2 and outside == 1


def test_a_deep_area_gets_more_rows_and_the_usual_one_still_gets_three():
    import make_wipe_area as W
    z = dict(table=VIEW['table'])
    three = W.build(.5, .5, .4, 0., None, table_view=z)
    assert len(three['plan']['row_centres_v']) == 3
    deep = W.build(.5, .5, .4, 0., None, table_view=z, rows=5)
    assert len(deep['plan']['row_centres_v']) == 5
    near = W.build(.5, .3, .4, 0., None, table_view=z, v0_m=.05)
    assert near['plan']['row_centres_v'] == pytest.approx([.1625, .1375])
    assert near['area_view']['depth'] == pytest.approx(.3)
    assert near['area_view']['area'][0][0] == pytest.approx(.4 + W.FRONT_M + .05)     # the area starts .05 in from the edge


def test_rect_plan_returns_home_and_covers_the_rectangle():
    import make_wipe_area as W
    home = (-.13, .02, .03)
    document = W.build(.45, .30, .40, 0., None, table_view=dict(table=VIEW['table']), v0_m=.05, home=home, yaw_rad=.01)
    assert document['stages'][-1][0].startswith('Return to the start')
    z = (np.zeros(3), np.eye(3))
    base = trajectory_from_spec({'frame': 'start', 'hands': {'right': document['base'], 'left': 'hold'}}, {'right': z, 'left': z})
    assert np.allclose(base.sample(base.duration)['right'].position[:2], home[:2], atol=1e-6)
    assert W.coverage(document) > .9


def test_hover_plan_holds_above_touch_without_wiping():
    import make_wipe_area as W
    document = W.build(.30, .20, .40, 0., None, table_view=dict(table=VIEW['table']), v0_m=.15, liftoff_m=.03, hover_hold_s=120.)
    labels = [stage[0] for stage in document['stages']]
    assert any(label.startswith('Hover 3.0 cm above touch') for label in labels)
    assert not any(label.startswith('Wipe') for label in labels)


def test_a_hand_held_back_at_the_start_joins_the_same_path():
    import make_wipe_area as W
    z = (np.zeros(3), np.eye(3))
    home = (-.13, .02, .03)
    carry = np.array([.5059, -.2453, .94337])

    def positions(offset):
        document = W.build(.45, .30, .40, 0., None, table_view=dict(table=VIEW['table']), v0_m=.05, home=home,
                           hand_offset=offset)
        start = carry + np.array([*offset, 0.])
        hand = trajectory_from_spec({'frame': 'start', 'hands': {'right': document['hands']['right'], 'left': 'hold'}},
                                    {'right': (start, np.eye(3)), 'left': z})
        times = np.linspace(14., hand.duration, 12)
        return start, np.array([hand.sample(t)['right'].position for t in times])

    _, plain = positions((0., 0.))
    start, held = positions((-.15, 0.))
    assert np.allclose(plain, held, atol=1e-4)                 # after the first move the two plans coincide, home included
    assert start[0] == pytest.approx(.5059 - .15)


def test_approach_holds_the_hand_back():
    plain = T.build_approach(VIEW, .40, 0., .33)
    held = T.build_approach(VIEW, .40, 0., .33, retract_m=.15)
    assert held['hands']['right'][1]['by'][0] == pytest.approx(plain['hands']['right'][1]['by'][0] - .15)


def test_a_fat_blob_like_the_eraser_is_not_ink_but_a_thick_stroke_is(tmp_path):
    rect = np.full((300, 400, 3), 235, np.uint8)
    cv2.polylines(rect, [np.array([[40, 60], [200, 70], [220, 150]], np.int32)], False, (40, 30, 30), 9)      # 18 mm stroke
    cv2.ellipse(rect, (320, 60), (30, 40), 0, 0, 360, (60, 70, 120), -1)                                      # 6 x 8 cm blob
    cv2.polylines(rect, [np.array([[300, 120], [330, 150]], np.int32)], False, (40, 30, 30), 6)               # rim bit nearby
    valid = np.ones(rect.shape[:2], np.uint8)
    with_filter = dirt_map.mark_mask(rect, valid)
    without = dirt_map.mark_mask(rect, valid, max_stroke_m=None)
    assert without[40:80, 300:340].sum() > 1000 and with_filter[20:100, 280:360].sum() == 0
    assert with_filter[50:80, 40:200].sum() > 500          # the thick pen stroke stays


def test_monitor_steps_follow_a_two_plan_run(tmp_path):
    import run_panel as P
    (tmp_path / 'multi_phase').write_text('')
    scrub = {'stages': [['Approach: drive to face the table', 0., 20.], ['Wipe: follow the line', 20., 100.], ['Return to the very first start', 100., 120.]]}
    (tmp_path / 'plan.yaml').write_text(yaml.safe_dump({'stages': [['Approach', 0., 12.]]}))
    events = []

    def log(name, **extra):
        events.append(dict(event=name, **extra))
        (tmp_path / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))

    def row(name=None, t=None, duration=None, finished=False, mode='trajectory'):
        trajectory = None if name is None else dict(name=name, time_s=t, duration_s=duration, finished=finished)
        return dict(diagnostic=dict(mode=mode, trajectory=trajectory))

    def where(r=None, closed=False, mode='robot'):
        stages, current, overall, fraction, waiting = P.flow(tmp_path, mode, 0.365, '', r, closed)
        return stages[current]['label'], overall, fraction, waiting

    assert where()[0] == 'Connect to the robot'
    log('lift_ready')
    assert where(row(mode='hold'))[0] == 'Raise arms (carry pose)' or where(row(mode='hold'))[0].startswith('Look at the sheet from')
    log('sensing_done')
    label, overall, _, waiting = where(row(mode='hold'))
    assert 'GO' not in label or waiting is None
    log('plan_ready', plan='approach')
    label, o1, _, waiting = where(row(mode='hold'))
    assert waiting and 'drive up' in waiting
    log('go_confirmed')
    label, o2, fraction, waiting = where(row('approach_close', 6., 12.))
    assert label.startswith('Drive up') and fraction == pytest.approx(.5) and waiting is None and o2 > o1
    label, o3, _, _ = where(row('approach_close', 12., 12., True))
    assert label.startswith('Look at the sheet again') and o3 > o2
    (tmp_path / 'plan_2.pending.yaml').write_text(yaml.safe_dump(scrub))
    log('plan_ready', plan='scrub')
    label, o4, _, waiting = where(row('approach_close', 12., 12., True))
    assert waiting and 'scrub' in waiting and o4 > o3
    log('go_confirmed')
    (tmp_path / 'plan_2.pending.yaml').rename(tmp_path / 'plan_2.yaml')
    label, o5, fraction, _ = where(row('trace', 50., 120.))
    assert label == 'Wipe: follow the line' and fraction == pytest.approx(50 / 120) and o5 > o4
    assert where(row('trace', 110., 120.))[0].startswith('Return to the very first')
    label, o6, _, _ = where(row('trace', 120., 120., True))
    assert label == 'Lower the arms' and o6 > o5
    label, o7, _, _ = where(row(mode='startup_complete'))
    assert label == 'Lower the arms'
    label, o8, _, _ = where(row(mode='hold'), closed=True)
    assert label.startswith('Look at the sheet again and measure')
    (tmp_path / 'verification.json').write_text('{}')
    label, o9, _, _ = where(row(mode='hold'), closed=True)
    assert label == 'Finished' and o9 == pytest.approx(1.)
    assert where(row(mode='hold'), closed=True, mode='sim')[0] == 'Finished'


def test_a_follow_up_plan_is_drawn_where_the_run_stands():
    import run_panel as P
    document = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs/trajectories/moving_circle.yaml').read_text())
    plain = P.plan(document, .365)
    moved = P.plan(dict(document, origin_odom=[.3, .1, 0.]), .365)
    assert np.allclose(np.array(moved['hand'])[:, 1] - np.array(plain['hand'])[:, 1], .3, atol=1e-3)


def test_arms_up_skips_the_swing_up_clearance():
    """Run 003436: after the drive in the robot stood 0.298 m from the table, and the plan refused for a carry swing that
    is already over. The first plan still needs the clearance; the one made with the arms up does not."""
    line = np.array([[.35, -.1 + .01 * i] for i in range(20)])
    view = dict(VIEW)
    with pytest.raises(ValueError, match='0.30 m'):
        T.build_trace(line, view, gap_m=.29, corner_right_m=-.3, yaw_rad=0., leg_u_m=.8, shape='circle')
    T.build_trace(line, view, gap_m=.29, corner_right_m=-.3, yaw_rad=0., leg_u_m=.8, shape='circle', arms_up=True)


def test_a_held_back_hand_is_drawn_from_where_it_starts():
    """Run 013209: the second plan starts with the hand 15 cm back from the carry pose, and the monitor drew it from the
    carry pose itself, 15 cm too far forward."""
    import run_panel as P
    document = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs/trajectories/moving_circle.yaml').read_text())
    plain = P.plan(document, .365)
    held = P.plan(dict(document, plan=dict(document.get('plan') or {}, hand_offset=[-.15, 0.])), .365)
    assert np.allclose(np.array(held['hand'])[:, 1] - np.array(plain['hand'])[:, 1], -.15, atol=1e-3)


def test_a_smear_beside_the_old_line_is_not_the_old_line():
    """Run 013809: ink smeared next to the line counted as left because it lay within 6 mm of it. What was there and is
    not there now is cleared, new marks or not."""
    before = np.zeros((100, 100), bool); before[40:60, 20:80] = True
    after = np.zeros_like(before); after[62:70, 20:80] = True        # a smear just below, 2 mm from nothing of the line
    roi = np.ones_like(before)
    result = dirt_map.cleared(before, after, roi)
    assert result['cleared_pct'] == 100. and result['cleared_length_pct'] == 100.
    kept = dirt_map.cleared(before, before, roi)
    assert kept['cleared_pct'] == 0.


def test_the_line_is_carried_on_past_both_ends_along_its_direction(monkeypatch):
    line = np.c_[np.linspace(.4, .8, 201), np.full(201, .3)]       # straight, along u
    monkeypatch.setattr(reach, 'contains', lambda info, p: np.ones(len(p), bool))      # the whole plane is writable
    out = T.extend_ends(line, .05, None)
    assert out[0, 0] == pytest.approx(.35, abs=.003) and out[-1, 0] == pytest.approx(.85, abs=.003)
    assert np.allclose(out[:, 1], .3, atol=1e-6)
    short = T.extend_ends(line, .05, None, max_span_m=.43)           # the base could slide only 43 cm: it shrinks
    assert .4 < np.ptp(short[:, 0]) <= .43 + 1e-9
    monkeypatch.setattr(reach, 'contains', lambda info, p: p[:, 0] < .82)               # the far end is not writable
    assert T.extend_ends(line, .05, None)[-1, 0] < .82
