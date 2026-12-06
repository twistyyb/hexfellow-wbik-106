"""A run that waits for its plan reports the lift, starts on the plan file, and stops on abort."""
import json
from pathlib import Path

import pytest

from hexfellow_deploy.workspace import activate

activate(Path(__file__).resolve().parents[1])

from hexfellow_deploy.control.pending_plan import PendingPlan
from hexfellow_deploy.robot.joints import LIFT


class Executor:
    def __init__(self):
        self.calls = []

    def start_carry(self, preset, measured):
        self.calls.append('carry')

    def start_trajectory(self, document):
        self.calls.append(document['name'])


def test_pending_plan_reports_the_lift_then_starts_the_carry_and_plan(tmp_path):
    plan, executor = tmp_path / 'plan.yaml', Executor()
    pending = PendingPlan(plan, tmp_path, every=2)
    measured = dict(joint_positions={LIFT: 0.38})
    assert not pending.poll(executor, measured)
    assert json.loads((tmp_path / 'ready.json').read_text()) == dict(lift_m=0.38)
    assert not pending.poll(executor, measured) and executor.calls == []
    plan.write_text('name: sensed\n')
    assert not pending.poll(executor, measured)
    assert pending.poll(executor, measured) and executor.calls == ['carry', 'sensed']


def test_pending_plan_aborts(tmp_path):
    pending = PendingPlan(tmp_path / 'plan.yaml', tmp_path, every=1)
    (tmp_path / 'abort').write_text('Operator did not confirm.')
    with pytest.raises(RuntimeError, match='did not confirm'):
        pending.poll(Executor(), dict(joint_positions={LIFT: 0.38}))
