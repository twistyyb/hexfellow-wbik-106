"""Motion plan for moving the box between the table and the platform under it.

Positions are planned from the middle of the table's near edge: u goes in over the table, v to the left, z up from
the floor. The hands keep a fixed pose on the box and the base stays right behind it, so while it is carried the base does the
travel along the floor, the lift does most of the height, and the arms only make up the difference.

Every coordinate is a sum of smooth moves whose times may overlap, so consecutive moves blend without a stop. In the
carry the lift travels the whole time and each other move starts as soon as the box's clearance allows.
"""
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pinocchio as pin

from ..robot.joints import SIDES
from ..trajectory.trajectory import quintic, ramped
from ..wiping.table import TOP_THICKNESS_M
from .scene import PLATFORM, TABLE

BASE_BEHIND_BOX_M = 0.45        # base centre to box centre while the hands hold the box
CONTACT_M = (0.02, 0.02)        # hand TCP from the box centre: along the box, and up
HAND_TILT_RAD = math.radians(30)
# The hand presses with its side, resting on the wrist housing's edge and the hand's tip. In the TCP frame the line
# through both is turned this far from the hand's axis, and passes this far from the TCP (measured on the model).
HAND_TOE_IN_RAD = math.radians(10.6)
HAND_HALF_THICKNESS_M = 0.015
OPEN_GAP_M = 0.08               # each hand to its face before squeezing and after letting go
STANDOFF_M = 0.38               # extra distance from which the hands drive straight in beside the box
RETREAT_M = 0.50
RAISE_M = 0.06
RAISE_S, DRIVE_S, LIFT_LAG_S, BLEND_S = 2.5, 6.0, 0.5, 2.0
EDGE_CLEARANCE_M = 0.05         # planned gap between the backed-off box and the table edge
MIN_CLEARANCE_M = 0.04          # least planned gap to the tabletop and platform while the box is under way
UNDER_WAY_M = 0.02              # under way: this far from both its start and its goal, seen from above
LIFT_M = {TABLE: 0.39, PLATFORM: 0.015}
LIFT_SPEED_M_S = 0.022
# Reach and body limits measured on the robot model (docs/BOX_PICKUP.md).
MIN_CONTACT_HEIGHT_M = 0.28     # lowest hold with the lift down and the chassis behind the box
COLUMN_FRONT_M = 0.168
CHASSIS_FRONT_M, CHASSIS_HALF_WIDTH_M = 0.309, 0.23
COLUMN_MARGIN_M, CHASSIS_MARGIN_M = 0.03, 0.015
MAX_BASE_TURN_RAD = math.radians(5)     # more would swing a chassis corner into the platform; the arms turn the rest
MAX_BOX_TURN_RAD = {TABLE: math.radians(22), PLATFORM: math.radians(8)}     # under the table an elbow nears its underside
# Elbows-back arm postures (left arm; the right mirrors it) that clear the table edge at each lift height.
REST = {PLATFORM: (1.20, 1.64, 0.76, 0.33, -0.89, 0.13, 0.43), TABLE: (1.50, 1.49, 1.07, 1.46, -1.34, 0.31, -0.39)}
MIRROR = (-1, 1, -1, 1, -1, 1, -1)


# Columns: the pressing side's outward normal, the jaw axis and the pressing line, in the TCP frame.
TOE_IN = pin.utils.rotate("y", -HAND_TOE_IN_RAD)


class Unreachable(ValueError):
    pass


class Channel:
    """A start value plus smooth moves; each adds its change over its own time window."""

    def __init__(self, start):
        self.start, self.moves = np.asarray(start, dtype=float), []

    def move(self, start_s, duration_s, change, ramp_s=None):
        self.moves.append((start_s, duration_s, np.asarray(change, dtype=float), ramp_s))
        return self

    def __call__(self, t):
        value = self.start.copy()
        for start, duration, change, ramp in self.moves:
            local = min(max(t - start, 0.0), duration)
            value = value + change * (quintic(local / duration) if ramp is None else ramped(local, duration, ramp))[0]
        return value


@dataclass
class Phase:
    """base(t) -> odometry (x, y, yaw); lift(t) -> m; hands(t, gap) -> {side: (position, rotation)}, odometry."""
    name: str
    duration: float
    base: Callable
    lift: Callable
    hands: Callable


def rotz(yaw):
    return pin.utils.rotate("z", float(yaw))


def compose(pose, offset):
    """Planar (x, y, yaw) offset applied in the pose's own frame."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.array([pose[0] + c * offset[0] - s * offset[1], pose[1] + s * offset[0] + c * offset[1],
                     pose[2] + offset[2]])


def hand_on_box(side, half, gap):
    """Hand pose in the box frame: its flat side faces the box, pointing forward and down."""
    out = 1.0 if side == "left" else -1.0
    z = np.array([math.cos(HAND_TILT_RAD), 0.0, -math.sin(HAND_TILT_RAD)])
    x = np.array([0.0, -out, 0.0])
    position = np.array([CONTACT_M[0], out * (half + HAND_HALF_THICKNESS_M + gap), CONTACT_M[1]])
    return position, np.column_stack([x, np.cross(z, x), z]) @ TOE_IN.T


def rest_pose(side, lift):
    low, high = np.array(REST[PLATFORM]), np.array(REST[TABLE])
    share = np.clip((lift - LIFT_M[PLATFORM]) / (LIFT_M[TABLE] - LIFT_M[PLATFORM]), 0, 1)
    pose = low + share * (high - low)
    return pose * MIRROR if side == "right" else pose


def slab_gap(u, z, yaw, half, front, bottom, top):
    """Distance from the box to a slab that starts at u = front, seen from the side."""
    reach = half * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
    return math.hypot(max(front - (u + reach), 0.0), max((z - half) - top, bottom - (z + half), 0.0))


class BoxMove:
    """Plans one pickup from the sensed table and box: where the box is now decides which way it goes."""

    def __init__(self, table, box_xyzyaw, description):
        x, y, yaw = table["pose_odometry_xyyaw"]
        self.edge = compose((x, y, yaw), (-table["size_m"][0] / 2, 0.0, 0.0))
        self.surface = table["surface_height_m"]
        self.half = description["box"]["size_m"] / 2
        platform = description["platform"]
        self.platform_front, self.platform_top = platform["front_inset_m"], platform["height_m"]
        dx, dy = np.asarray(box_xyzyaw[:2]) - self.edge[:2]
        c, s = math.cos(yaw), math.sin(yaw)
        turn = (box_xyzyaw[3] - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        self.start = np.array([c * dx + s * dy, -s * dx + c * dy, box_xyzyaw[2], turn])
        self.source = TABLE if self.start[2] > self.surface else PLATFORM
        self.target = PLATFORM if self.source == TABLE else TABLE
        support = self.surface if self.target == TABLE else platform["height_m"]
        self.goal = np.array([platform["front_inset_m"] + self.half - 0.01, 0.0, support + self.half, 0.0])
        for label, (u, _, z, yaw_to_table), where in (("box", self.start, self.source), ("goal", self.goal, self.target)):
            contact = z + CONTACT_M[1]
            if contact < MIN_CONTACT_HEIGHT_M:
                raise Unreachable(f"The {label} is too low: the hands would hold it {contact:.2f} m above the floor and "
                                  f"can't get below {MIN_CONTACT_HEIGHT_M:.2f} m in front of the chassis")
            turn = min(abs(yaw_to_table), MAX_BASE_TURN_RAD)
            chassis = CHASSIS_FRONT_M * math.cos(turn) + CHASSIS_HALF_WIDTH_M * math.sin(turn)
            deepest = BASE_BEHIND_BOX_M * math.cos(turn) + min(-COLUMN_FRONT_M - COLUMN_MARGIN_M,
                                                               self.platform_front - chassis - CHASSIS_MARGIN_M)
            if not self.half <= u <= deepest:
                raise Unreachable(f"The {label} centre is {u:.2f} m in from the table edge; the robot can hold it "
                                  f"between {self.half:.2f} and {deepest:.2f} m")
            if abs(yaw_to_table) > MAX_BOX_TURN_RAD[where]:
                raise Unreachable(f"The {label} is turned {math.degrees(yaw_to_table):.0f} deg to the table edge; on the "
                                  f"{where} the arms can square up to it within "
                                  f"{math.degrees(MAX_BOX_TURN_RAD[where]):.0f} deg")

    # ------------------------------------------------------------------ frames
    def odometry(self, uvyaw):
        return compose(self.edge, uvyaw)

    def _base(self, uvyaw, behind=0.0):
        turn = min(max(uvyaw[2], -MAX_BASE_TURN_RAD), MAX_BASE_TURN_RAD)
        return self.odometry(compose((uvyaw[0], uvyaw[1], turn), (-BASE_BEHIND_BOX_M - behind, 0.0, 0.0)))

    def _hands_on_box(self, box, gap):
        x, y, yaw = self.odometry((box[0], box[1], box[3]))
        out = {}
        for side in SIDES:
            position, rotation = hand_on_box(side, self.half, gap)
            out[side] = np.array([x, y, box[2]]) + rotz(yaw) @ position, rotz(yaw) @ rotation
        return out

    # ------------------------------------------------------------------ phases
    def approach(self, base_now, lift_now, hands_now):
        """Drive to the standoff with the hands ready and the lift moving, then straight in beside the box.

        The hands are planned relative to the shoulders, so the elbows take their holding posture before the lift
        arrives; reaching low from high shoulders folds them the other way, up against the tabletop."""
        box = self.start
        standoff = self._base(box[[0, 1, 3]], STANDOFF_M)
        lift_s = abs(LIFT_M[self.source] - lift_now) / LIFT_SPEED_M_S + 1.5
        move_s = max(lift_s, 8.0)
        drive = Channel(base_now).move(0.0, move_s, standoff - base_now)
        drive_in = Channel(0.0).move(move_s - 2.0, 4.0, STANDOFF_M)
        lift = Channel(lift_now).move(0.0, lift_s, LIFT_M[self.source] - lift_now, 1.5)
        blend = Channel(0.0).move(0.0, 7.0, 1.0)
        ready = self.relative(self._hands_on_box(box, OPEN_GAP_M), self._base(box[[0, 1, 3]]), LIFT_M[self.source])
        begin = self.relative(hands_now, base_now, lift_now)
        base = lambda t: compose(drive(t), (float(drive_in(t)), 0.0, 0.0))
        return Phase("approach", move_s + 2.0, base, lift,
                     lambda t, gap: self._absolute(self._between(begin, ready, float(blend(t))), base(t), float(lift(t))))

    def squeeze(self):
        box = self.start
        return Phase("squeeze", math.inf, lambda t: self._base(box[[0, 1, 3]]), Channel(LIFT_M[self.source]),
                     lambda t, gap: self._hands_on_box(box, gap))

    def carry(self):
        """Back out, change height and go in as one move, with the lift travelling throughout.

        Moving up is the same path as moving down, run backwards.
        """
        down = self.source == TABLE
        top, bottom = (self.start, self.goal) if down else (self.goal, self.start)
        box, lift, duration = self._carry_down(top, bottom)
        if not down:
            forwards_box, forwards_lift = box, lift
            box, lift = lambda t: forwards_box(duration - t), lambda t: forwards_lift(duration - t)
        return Phase("carry", duration, lambda t: self._base(box(t)[[0, 1, 3]]), lift,
                     lambda t, gap: self._hands_on_box(box(t), gap))

    def _carry_down(self, top, bottom):
        """Each move starts as early as the box's clearance to the tabletop and the platform allows."""
        yaw = max(abs(top[3]), abs(bottom[3]))
        out = -self.half * (math.cos(yaw) + math.sin(yaw)) - EDGE_CLEARANCE_M
        lift_s = (LIFT_M[TABLE] - LIFT_M[PLATFORM]) / LIFT_SPEED_M_S + 1.5
        lift = Channel(LIFT_M[TABLE]).move(0.0, lift_s, LIFT_M[PLATFORM] - LIFT_M[TABLE], 1.5)
        # The arms are nearly straight at the platform: the lift must not rise from there ahead of the box.
        set_down = lift_s - LIFT_LAG_S
        # (duration, or None to last into the set-down; change)
        moves = [(RAISE_S, [0, 0, RAISE_M, 0]),
                 (DRIVE_S, [out - top[0], bottom[1] - top[1], 0, bottom[3] - top[3]]),
                 (None, [0, 0, bottom[2] - top[2], 0]),
                 (None, [bottom[0] - out, 0, 0, 0])]
        box, begin, end = Channel(top), 0.0, 0.0
        for duration, change in moves:
            for start in np.arange(begin, end + 0.05, 0.1):
                length = duration or set_down + BLEND_S - start
                trial = Channel(top)
                trial.moves = box.moves + [(start, length, np.array(change, dtype=float), None)]
                until = max(end, start + length)
                gap = self._least_clearance(trial, until, top, bottom)
                if gap >= MIN_CLEARANCE_M:
                    break
            else:
                raise Unreachable("No carry path keeps the box clear of the tabletop and the platform")
            box, begin, end = trial, start, until
        self.planned_clearance_m = float(gap)
        return box.move(set_down, RAISE_S, [0, 0, -RAISE_M, 0]), lift, set_down + RAISE_S

    def _least_clearance(self, box, duration, *ends):
        path = np.array([box(t) for t in np.arange(0.0, duration, 0.05)])
        away = np.min([np.linalg.norm(path[:, :2] - end[:2], axis=1) for end in ends], axis=0)
        return min((self._clearance(p) for p in path[away > UNDER_WAY_M]), default=math.inf)

    def _clearance(self, box):
        u, _, z, yaw = box
        return min(slab_gap(u, z, yaw, self.half, 0.0, self.surface - TOP_THICKNESS_M, self.surface),
                   slab_gap(u, z, yaw, self.half, self.platform_front, 0.0, self.platform_top))

    def release(self):
        return Phase("release", 2.0, lambda t: self._base(self.goal[[0, 1, 3]]), Channel(LIFT_M[self.target]),
                     lambda t, gap: self._hands_on_box(self.goal, gap))

    def retreat(self, hands_home):
        """Straight back out, then the hands return to where they started relative to the shoulders."""
        back = Channel(0.0).move(0.0, 6.0, RETREAT_M)
        blend = Channel(0.0).move(4.0, 7.0, 1.0)
        box = self.goal
        base = lambda t: self._base(box[[0, 1, 3]], float(back(t)))
        height = LIFT_M[self.target]
        begin = self.relative(self._hands_on_box(box, OPEN_GAP_M), self._base(box[[0, 1, 3]]), height)
        return Phase("retreat", 11.5, base, Channel(height),
                     lambda t, gap: self._absolute(self._between(begin, hands_home, float(blend(t))), base(t), height))

    # ------------------------------------------------------------------ hand poses relative to the shoulders
    @staticmethod
    def relative(hands, base, lift):
        R, origin = rotz(base[2]), np.array([base[0], base[1], lift])
        return {s: (R.T @ (p - origin), R.T @ rotation) for s, (p, rotation) in hands.items()}

    @staticmethod
    def _absolute(hands, base, lift):
        R, origin = rotz(base[2]), np.array([base[0], base[1], lift])
        return {s: (R @ p + origin, R @ rotation) for s, (p, rotation) in hands.items()}

    @staticmethod
    def _between(a, b, s):
        return {side: ((1 - s) * a[side][0] + s * b[side][0],
                       a[side][1] @ pin.exp3(s * pin.log3(a[side][1].T @ b[side][1]))) for side in SIDES}
