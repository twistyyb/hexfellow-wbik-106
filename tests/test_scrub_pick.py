import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import make_pick_wipe as pw  # noqa: E402
import make_trace_plan as T  # noqa: E402
import scrub_pick as S  # noqa: E402
from test_trace_line import VIEW  # noqa: E402


def plan(fraction=.6):
    line = np.c_[np.linspace(.69, .2, 150), .25 + .03 * np.sin(np.linspace(6, 0, 150))]
    view = dict(VIEW, area=[[1, 0], [1, -.9], [1.6, -.9], [1.6, 0]])
    document = T.build_trace(line, view, gap_m=.40, corner_right_m=-.3, yaw_rad=0., leg_u_m=.8, shape='circle',
                             hand_offset=(-.15, 0.), arms_up=True)
    document['plan']['hand_offset'] = [-.15, 0.]
    done = S.add_pick_and_place(document, at_fraction=fraction)
    return document, done


def test_all_three_tracks_end_together_and_the_stages_cover_the_run():
    document, done = plan()
    totals = [sum(s['duration'] for s in track) for track in (document['hands']['right'], document['hands']['left'], document['base'])]
    assert totals == pytest.approx([totals[0]] * 3, abs=1e-3)
    assert document['stages'][-1][2] == pytest.approx(totals[0], abs=.1)
    assert [s[1] for s in document['stages'][1:]] == pytest.approx([s[2] for s in document['stages'][:-1]], abs=.02)


def test_gripper_opens_closes_then_opens_in_that_order_within_the_hold_limit():
    document, done = plan()
    events = [kind for _, kind in pw.gripper_events(document)]
    assert events == ['open', 'close', 'open']
    assert done['held_s'] <= 120 - pw.GRIP_SPARE_S


def test_pick_is_before_the_put_down_which_is_after_the_pad_passes_and_the_plan_loads():
    document, done = plan()
    (t_open, _), (t_close, _), (t_release, _) = pw.gripper_events(document)
    assert t_close < t_release
    assert len(done['slides_m']) in (1, 2) and all(.1 < m < .9 for m in done['slides_m'])


def test_a_block_too_close_to_the_start_or_off_the_line_is_refused():
    with pytest.raises(ValueError):
        plan(.02)
    document, _ = plan()
    with pytest.raises(ValueError):
        S.add_pick_and_place(document, object_xy=(5., 5.))


def test_the_grasp_is_at_the_tubes_height_and_tilt_not_the_bottles():
    document, _ = plan()
    pick = document['pick']
    assert pick['object_top_m'][2] == pytest.approx(.7303 + .09, abs=1e-3)       # the tube: 9 cm, not the bottle's 21.5
    assert pick['tilt_deg'] == 75.


def test_the_right_pad_lifts_only_a_hand_span_over_the_tube():
    document, _ = plan()
    lifts = [s['by'][2] for s in document['hands']['right'] if s['type'] == 'line' and 'by' in s and s['by'][2] > .1 and s['duration'] == S.RIGHT_LIFT_S]
    assert lifts and max(lifts) == pytest.approx(.09 + S.RIGHT_CLEAR_M, abs=1e-3) and max(lifts) < .17


def test_gripper_events_of_a_plan_whose_left_hand_just_holds_is_empty():
    assert pw.gripper_events({'hands': {'left': 'hold', 'right': []}}) == []
