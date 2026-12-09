"""A trajectory planned while the run holds still, e.g. from the camera once the lift is in place.

The run writes <output>/ready.json (the measured lift) and holds. Whoever plans then writes the trajectory
file (atomically) to start the carry and the trajectory, or <output>/abort to end the run.
"""
import json
from pathlib import Path

import yaml

from ..robot.joints import LIFT
from .startup_pose import DEFAULT_STARTUP_POSE, load_ik_pose


class PendingPlan:
    def __init__(self, trajectory, output, every=50):
        self.trajectory, self.output = Path(trajectory), Path(output)
        self.every, self.ticks = every, 0

    def poll(self, executor, measured):
        """Call once per control tick. True once the plan has been started."""
        self.ticks += 1
        if self.ticks == 1:
            draft = self.output / 'ready.tmp'
            draft.write_text(json.dumps(dict(lift_m=measured['joint_positions'][LIFT])))
            draft.rename(self.output / 'ready.json')
        if self.ticks % self.every:
            return False
        if (self.output / 'abort').exists():
            raise RuntimeError('Run aborted before motion: ' + (self.output / 'abort').read_text().strip())
        if not self.trajectory.exists():
            return False
        document = yaml.load(self.trajectory.read_text(), Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
        executor.start_carry(load_ik_pose(DEFAULT_STARTUP_POSE), measured)
        executor.start_trajectory(document)
        return True


class FollowupPlans:
    """More plans for a run that is already moving: <output>/plan_2.yaml, plan_3.yaml, ... Each one starts, from where the
    run stands (same odometry frame, same lift, arms as they are), once the plan before it has finished."""

    def __init__(self, output, every=25):
        self.output, self.every, self.ticks, self.number = Path(output), every, 0, 2

    def poll(self, executor):
        """Call once per control tick. True when a follow-up plan has just been started."""
        self.ticks += 1
        if self.ticks % self.every:
            return False
        current = getattr(executor, 'trajectory', None)
        path = self.output / f'plan_{self.number}.yaml'
        if current is None or not current.finished or not path.exists():
            return False
        document = yaml.load(path.read_text(), Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
        executor.start_trajectory(document)
        self.number += 1
        return True
