"""Turn a trajectory sample into whole-body IK targets, applying the FollowOptions.

Everything here uses only controller state (the IK's own reference and the odometry base estimate),
never simulator truth.
"""
import numpy as np
import pinocchio as pin

from .trajectory import HandSample


def planar(xy_yaw):
    x, y, yaw = xy_yaw
    return pin.SE3(pin.exp3(np.array([0., 0., yaw])), np.array([x, y, 0.]))


class TrajectoryFollower:
    """Per-tick targets for the whole-body adapter from a trajectory and FollowOptions.

    odometry_frame: (origin, rotation) of the odometry frame in the frame the trajectory is written in
    (in simulation, the world frame). Returns world-frame poses for display plus body-frame derivatives.
    """

    def __init__(self, trajectory, options, odometry_frame):
        self.trajectory, self.options = trajectory, options
        self.origin, self.frame_rotation = (np.asarray(x, float) for x in odometry_frame)
        self.left_in_base = None

    def _to_world(self, pose):
        return self.frame_rotation @ pose.translation + self.origin, self.frame_rotation @ pose.rotation

    def targets(self, t, adapter):
        """Returns (world poses {side: (p, R)}, body twists, body accelerations); derivatives None if
        feedforward is off."""
        samples = dict(self.trajectory.sample(t))
        options = self.options
        if options.idle_arm == "hold_in_base":
            base = planar(adapter.base_estimate_pose())
            if self.left_in_base is None:
                self.left_in_base = base.actInv(adapter.reference_pad_poses()["left"])
            position, rotation = self._to_world(base * self.left_in_base)
            velocity = adapter.base_estimate_velocity()   # odometry frame
            # The hand rides with the base: its velocity is the base's at that point.
            arm = position - self._to_world(base)[0]
            w = self.frame_rotation @ np.r_[0., 0., velocity[2]]
            linear = self.frame_rotation @ np.r_[velocity[:2], 0.] + np.cross(w, arm)
            samples["left"] = HandSample(position, rotation, linear, w, np.zeros(3), np.zeros(3))
        poses = {side: s.pose for side, s in samples.items()}
        if not options.feedforward:
            return poses, None, None
        return (poses, {side: s.body_twist() for side, s in samples.items()},
                {side: s.body_acceleration() for side, s in samples.items()})
