import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from export_run import plan_stages, stage_at, stage_table, to_odometry  # noqa: E402
from run_events import log_event  # noqa: E402


def test_stages_come_from_the_plan_or_the_right_hand_segments():
    assert plan_stages({'stages': [['a', 0., 5.], ['b', 5., None]]}) == [('a', 0., 5.), ('b', 5., None)]
    stages = plan_stages({'hands': {'right': [{'type': 'hold', 'duration': 2}, {'type': 'line', 'duration': 3}]}})
    assert [s[1:] for s in stages] == [(0., 2.), (2., 5.)]
    assert stage_at(stages, 1.) == stages[0][0] and stage_at(stages, 4.) == stages[1][0]
    assert stage_at(stages, 99.) == stages[-1][0]


def test_stage_table_merges_consecutive_rows_of_one_stage():
    rows = [dict(stage='a', t_s=0., mono_s=10.), dict(stage='a', t_s=1., mono_s=11.), dict(stage='b', t_s=2., mono_s=12.)]
    table = stage_table(rows)
    assert [(s['stage'], s['start_s'], s['end_s']) for s in table] == [('a', 0., 1.), ('b', 2., 2.)]


def test_robot_point_to_odometry_frame():
    x, y, z = to_odometry([1., 0., .5], (2., 3., 3.141592653589793 / 2))
    assert abs(x - 2.) < 1e-9 and abs(y - 4.) < 1e-9 and z == .5


def test_events_append_one_json_line_each(tmp_path):
    log_event(tmp_path, 'lift_ready', lift_m=.39)
    log_event(tmp_path, 'plan_handed')
    rows = [json.loads(l) for l in (tmp_path / 'events.jsonl').read_text().splitlines()]
    assert [r['event'] for r in rows] == ['lift_ready', 'plan_handed'] and rows[0]['lift_m'] == .39
    assert rows[1]['mono_s'] >= rows[0]['mono_s']
