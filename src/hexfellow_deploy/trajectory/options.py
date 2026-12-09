"""Switchable behaviours for following a trajectory. Each can be set in a trajectory file's 'options:'
section or overridden on the command line.
See docs/TRAJECTORIES.md for what each one does and what it costs."""
from dataclasses import asdict, dataclass, fields, replace

import numpy as np

IDLE_ARM_MODES = ("trajectory", "hold_in_base")


@dataclass(frozen=True)
class FollowOptions:
    # Send the trajectory's velocity and acceleration with each pose, not just the pose.
    feedforward: bool = True
    # Let the right pad turn freely about its own axis (a round pad doesn't care): the IK drops the cost
    # on that rotation, so the wrist roll isn't forced to follow the path's heading.
    free_pad_roll: bool = False
    # With free_pad_roll, the remaining cost on that rotation (the normal orientation cost is 2.1);
    # 0.05 or less let the wrist spin too fast in testing.
    pad_roll_cost: float = 0.5
    # Left arm: 'trajectory' tracks the trajectory's left target; 'hold_in_base' keeps the left hand
    # where it is relative to the base, so its joints stay still while the base moves.
    idle_arm: str = "trajectory"
    # Damp base velocity so it glides instead of following every stroke: cost on base x/y speed and on
    # yaw rate (0 = off). Hand tracking is unaffected while the arm can reach.
    base_damping_linear: float = 0.
    base_damping_yaw: float = 0.
    # Arm joint speed cap for this trajectory, rad/s; None keeps the whole-body adapter's (1.2, chosen
    # for hand dragging). Fast wiping strokes need the elbow at about 1.6 rad/s; below that the solver
    # borrows base motion on every stroke. Can only narrow the profile's own joint limits.
    arm_speed_cap_rad_s: float | None = None
    # Multiplies the pull of the arms toward their rest pose (elbow down), which acts only in the
    # directions that leave the hands in place. 1 keeps the profile's weak pull, under which the wiping
    # elbow flips up and back on every stroke.
    arm_posture_scale: float = 1.
    # Right arm rest pose (7 joint angles, rad) in place of the profile's. The profile's has the elbow
    # swung out past horizontal; scripts/elbow_down_pose.py computes one with the elbow lower.
    right_arm_rest_rad: tuple | None = None
    # Predict the base pose forward over the odometry delay from the commanded base velocity.
    delay_compensation: bool = False
    # If set, the assumed odometry delay in seconds; otherwise each report's own timestamp is used.
    assumed_odometry_delay_s: float | None = None
    # Guide the base with a soft reference: Eva's recommended trajectory for wiping laps, otherwise one
    # computed from the hand path (trajectory/base_reference.py), averaged over base_reference_window_s
    # and evaluated base_reference_lead_s ahead. Costs set how strongly the base follows it.
    base_reference: bool = True
    base_reference_cost: float = 200.
    base_reference_yaw_cost: float = 50.
    base_reference_window_s: float = 3.
    base_reference_lead_s: float = 0.
    # Keep the hand-path base reference at the start's forward position and heading, so the base only
    # slides sideways (along a table edge) and the arm does all the reaching.
    base_reference_sideways_only: bool = False
    # With sideways only: hold forward position and heading from this time on (after an approach drive).
    base_reference_sideways_from_s: float = 0.

    def __post_init__(self):
        if self.idle_arm not in IDLE_ARM_MODES:
            raise ValueError(f"idle_arm must be one of {IDLE_ARM_MODES}")
        costs = (self.pad_roll_cost, self.arm_posture_scale, self.base_damping_linear, self.base_damping_yaw, self.base_reference_cost,
                 self.base_reference_yaw_cost,
                 self.base_reference_window_s, self.base_reference_lead_s, self.base_reference_sideways_from_s)
        if not all(np.isfinite(c) and c >= 0 for c in costs):
            raise ValueError("Option costs and times must be finite and non-negative")
        cap = self.arm_speed_cap_rad_s
        if cap is not None and not (np.isfinite(cap) and cap > 0):
            raise ValueError("arm_speed_cap_rad_s must be finite and positive")
        rest = self.right_arm_rest_rad
        if rest is not None and (len(rest) != 7 or not np.all(np.isfinite(rest))):
            raise ValueError("right_arm_rest_rad needs seven finite joint angles")
        delay = self.assumed_odometry_delay_s
        if delay is not None and not (np.isfinite(delay) and delay >= 0):
            raise ValueError("assumed_odometry_delay_s must be finite and non-negative")

    @classmethod
    def from_dict(cls, values):
        values = dict(values or {})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown options {sorted(unknown)}")
        if values.get("right_arm_rest_rad") is not None:
            values["right_arm_rest_rad"] = tuple(float(v) for v in values["right_arm_rest_rad"])
        return cls(**values)

    def updated(self, **changes):
        """Copy with the changes that are not None (command-line overrides)."""
        return replace(self, **{k: v for k, v in changes.items() if v is not None})

    def describe(self):
        return asdict(self)
