"""Move objects out of the wiping path with the free (left) hand while the right hand keeps wiping.

Stretch goal 1 of PROJECT_PLAN.md. Any number of objects per run, handled one at a time, so they
should be some way apart along the path (about 0.5 m or more on a long side).

Inputs are only what the robot has: the tracked objects from head-camera depth
(``object_detection.ObjectTracker``, odometry frame), the sensed table the lap was planned on, the
planned wiping trajectory and base reference, the controller's own base estimate and the gripper's
measured state. Simulator truth is never used.

Cycle, per object:
  watching   Every ``check_period_s``, find the first time the right pad's planned path comes within
             ``clearance_m`` of each fresh, well-tracked object (pad radius + the object's half
             diagonal + margin). The earliest is the next obstacle. The lap always travels toward the
             robot's left, so it is on the left hand's side. The pickup is timed with the planned base
             trajectory so that the hand reaches the object when it is about straight ahead of the base
             (``grasp_side_m``): the base sits at the table keep-out, turned toward the travel
             direction, which swings the left shoulder back, so straight ahead is the shortest reach.
  approach / descend / close / lift / verify
             Gripper open, tool tilted ``grasp_tilt_deg`` away from the robot about the jaw axis (the
             jaws close across the object's faces); down to ``grasp_height_m`` above the sensed table;
             close; the gripper's measured state must read 'between'; lift; the camera must no longer
             see the object on the table there. Otherwise: open, back off, leave that object alone.
  stow / holding
             Hold it above the table on the left, riding with the base, until the pad's planned path
             never again comes within ``place_clearance_m`` of where the object stood: that spot is
             wiped and out of the rest of the path.
  shift      Pause the lap. Lift the right hand by ``right_lift_m`` and back the base along the
             table edge until the spot is straight ahead of it: the same reach as the grasp, with the
             right hand riding along to the right of the spot, so the arms never cross.
  place / release / retreat / place_verify / return
             Set the object down there, open, back off, check with the camera that it is on the table,
             and bring the left hand back to its held pose.
  unshift    Base and right hand back exactly to where the lap paused; the lap resumes.
While the left hand is busy, if another object would be reached before the hand can deal with it,
the lap pauses until the hand is free (not while holding, which would wait forever).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pinocchio as pin

from ..trajectory.trajectory import HandSample


@dataclass
class PickupSettings:
    clearance_m: float = .09        # pad within this of the object centre = it would hit
    place_clearance_m: float = .10  # the put-down spot: the pad never again comes this close
    lead_s: float = 32.             # without a base reference: start this long before the pad arrives
    grasp_side_m: float = -.05      # object this far left of the base centre (negative: right) when the hand gets there
    horizon_s: float = 90.
    check_period_s: float = .5
    min_frames: int = 5             # object must be tracked this well
    max_age_s: float = 1.           # and seen this recently
    not_before_s: float = 10.       # no pickup during the lap's lead-in (base driving to the table)
    approach_s: float = 5.
    hover_m: float = .10
    descend_s: float = 3.
    close_s: float = 1.5
    lift_s: float = 3.
    lift_m: float = .12
    verify_s: float = 1.2
    stow_s: float = 5.
    stow_height_m: float = .25      # above the table
    stow_offset_base_m: tuple = (-.05, .05)   # from the hand's home pose, base frame (x back, y left)
    grasp_height_m: float = .032    # TCP above the table: pads span 1.5-4.9 cm, finger tips 1.2 cm clear
    grasp_tilt_deg: float = 40.     # tool tilted away from the robot, about the jaw axis (reach)
    place_height_m: float = .037    # TCP above the table when letting go (object 5 mm up)
    release_s: float = 1.
    shift_s: float = 6.
    max_shift_m: float = 1.2
    right_lift_m: float = .10
    pause_margin_s: float = 4.
    put_back: bool = True           # False: keep holding the object for the rest of the lap

    @property
    def pick_s(self):
        """Time from starting the approach until the object is lifted and checked."""
        return self.approach_s + self.descend_s + self.close_s + self.lift_s + self.verify_s


def _smooth(t, duration):
    a = min(max(t / duration, 0.), 1.)
    return a * a * a * (a * (6 * a - 15) + 10), (30 * a * a * (a - 1) ** 2 / duration if 0 < a < 1 else 0.)


def _blend(start, end, a, da):
    """Interpolate two HandSamples: positions linearly, rotations along the geodesic."""
    p = (1 - a) * start.position + a * end.position
    delta = pin.log3(start.rotation.T @ end.rotation)
    R = start.rotation @ pin.exp3(a * delta)
    v = (1 - a) * start.linear_velocity + a * end.linear_velocity + da * (end.position - start.position)
    w = (1 - a) * start.angular_velocity + a * end.angular_velocity + da * (start.rotation @ delta)
    zero = np.zeros(3)
    return HandSample(p, R, v, w, zero, zero)


def grasp_rotation(yaw_odometry, reach_world, jaw_hint_world, odometry_rotation, tilt_deg=40.):
    """World rotation of the grasp. The jaw (y) axis is horizontal, along the object face that runs most
    across the reach direction (base to object), signed like jaw_hint_world (the hand's current jaw
    direction) to save wrist roll. Tool z (out of the fingers) points down, tilted tilt_deg away from the
    robot about the jaw axis: the reach the arm lacks pointing straight down (as for the wiping pad).
    The pads stay parallel to the object's side faces."""
    reach = np.r_[np.asarray(reach_world, float)[:2], 0.]
    reach /= max(np.linalg.norm(reach), 1e-9)
    across = np.cross([0., 0., 1.], reach)
    best = None
    for k in range(4):
        angle = yaw_odometry + k * math.pi / 2
        y = odometry_rotation @ np.array([math.cos(angle), math.sin(angle), 0.])
        score = (abs(y @ across), y @ jaw_hint_world)
        if best is None or score > best[0]:
            best = (score, y)
    y = best[1]
    away = reach - (reach @ y) * y
    away /= max(np.linalg.norm(away), 1e-9)
    tilt = math.radians(tilt_deg)
    z = -math.cos(tilt) * np.array([0., 0., 1.]) + math.sin(tilt) * away
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


GRIPPER = {'approach': 1, 'descend': 1, 'close': 0, 'lift': 0, 'verify': 0, 'stow': 0, 'holding': 0,
           'shift': 0, 'place': 0, 'release': 1, 'retreat': 1, 'place_verify': 1, 'return': 1,
           'unshift': 1, 'back_off': 1, 'back_home': 1}     # contract: 1 = open, 0 = close; None = hold
PICKING = ('approach', 'descend', 'close', 'lift', 'verify')
PLACING = ('shift', 'place', 'release', 'retreat', 'place_verify', 'return', 'unshift')


class ObstaclePickup:
    """Drives the left hand and gripper (and, while putting an object down, the right hand and the base
    reference) over a TrajectoryPlayback whose left arm holds in the base.

    Call before_tick() right after playback.before_tick() and before loop.tick()."""

    def __init__(self, loop, playback, sensing, settings=None, log=print):
        if playback.options.idle_arm != 'hold_in_base':
            raise ValueError("picking needs the left arm free: the lap's idle_arm must be hold_in_base")
        self.loop, self.playback, self.sensing = loop, playback, sensing
        self.settings = settings or PickupSettings()
        self.follower = playback.follower
        self.origin, self.frame_rotation = self.follower.origin, self.follower.frame_rotation
        self.log = log
        self.state, self.state_t = 'watching', 0.
        self.target = None           # dict: centre (odometry), yaw, hit_s (trajectory time)
        self.segment = None          # (start HandSample or callable, end, duration)
        self.right_segment = None
        self.next_check = 0.
        self.paused_by = None        # 'pick', 'place' or 'busy' while we hold the lap
        self.ignored = []            # centres (odometry) of objects given up on
        self.placed = []             # centres (odometry) where objects were put down
        self.events = []
        self.grasp = None
        self.done_count = 0

    # ------------------------------------------------------------------ frames
    def _odometry_to_world(self, p):
        return self.frame_rotation @ np.asarray(p, float) + self.origin

    def _world_to_odometry(self, position, rotation):
        return self.frame_rotation.T @ (np.asarray(position, float) - self.origin), self.frame_rotation.T @ rotation

    def _base(self):
        x, y, yaw = self.loop.adapter.base_estimate_pose()
        return pin.SE3(pin.exp3(np.array([0., 0., yaw])), np.array([x, y, 0.]))

    def _in_base_sample(self, pose_in_base):
        """World HandSample of a pose fixed in the base frame, with the base's velocity."""
        base = self._base()
        world = base * pose_in_base
        position, rotation = self.frame_rotation @ world.translation + self.origin, self.frame_rotation @ world.rotation
        velocity = self.loop.adapter.base_estimate_velocity()
        w = self.frame_rotation @ np.r_[0., 0., velocity[2]]
        arm = position - (self.frame_rotation @ base.translation + self.origin)
        linear = self.frame_rotation @ np.r_[velocity[:2], 0.] + np.cross(w, arm)
        zero = np.zeros(3)
        return HandSample(position, rotation, linear, w, zero, zero)

    def _to_base(self, sample):
        """A world pose as a pose fixed in the current base frame."""
        p, R = self._world_to_odometry(sample.position, sample.rotation)
        return self._base().actInv(pin.SE3(R, p))

    @staticmethod
    def _world_sample(position, rotation):
        zero = np.zeros(3)
        return HandSample(np.asarray(position, float), np.asarray(rotation, float), zero, zero, zero, zero)

    def _home(self):
        """The follower's left pose: held in the base where the lap started."""
        return None if self.follower.left_in_base is None else self._in_base_sample(self.follower.left_in_base)

    def _table_height(self):
        return self.sensing.estimate()['surface_height_m']

    # ------------------------------------------------------------------ prediction
    def _hit_time(self, centre_odometry, now, clearance, horizon=None):
        """First trajectory time >= now when the right pad comes within clearance of the point."""
        point = self._odometry_to_world(centre_odometry)[:2]
        trajectory = self.playback.trajectory
        end = trajectory.duration if horizon is None else min(now + horizon, trajectory.duration)
        for t in np.arange(now, end, .25):
            if np.linalg.norm(trajectory.sample(t)['right'].position[:2] - point) < clearance:
                return float(t)
        return None

    def _near(self, xy, centres, radius=.06):
        return any(np.linalg.norm(np.asarray(xy[:2]) - np.asarray(c[:2])) < radius for c in centres)

    def _obstacles(self, now, exclude=()):
        s = self.settings
        found = []
        for obj in self.sensing.objects():
            if obj['frames'] < s.min_frames or obj['age_s'] > s.max_age_s:
                continue
            if self._near(obj['centre_odometry'], list(self.ignored) + list(exclude)):
                continue
            hit = self._hit_time(obj['centre_odometry'], now, s.clearance_m, s.horizon_s)
            if hit is not None:
                found.append(dict(centre=np.asarray(obj['centre_odometry'], float), yaw=obj['yaw_odometry'],
                                  size=obj['size_m'], hit_s=hit))
        return sorted(found, key=lambda o: o['hit_s'])

    def _time_to_start(self, obstacle, now):
        """With the lap's base reference: start once, at the moment the hand would get there (approach +
        descend), the object will be no more than grasp_side_m to the left of the planned base."""
        s = self.settings
        reference = self.playback.reference
        if reference is None:
            return obstacle['hit_s'] - now <= s.lead_s
        x, y, yaw = reference(min(now + s.approach_s + s.descend_s, self.playback.trajectory.duration))
        side = -math.sin(yaw) * (obstacle['centre'][0] - x) + math.cos(yaw) * (obstacle['centre'][1] - y)
        return side <= s.grasp_side_m or obstacle['hit_s'] - now <= s.pick_s + s.pause_margin_s

    def _refresh_target(self):
        """While approaching, follow the object's track if it moved slightly (e.g. nudged)."""
        for obj in self.sensing.objects():
            if obj['age_s'] <= self.settings.max_age_s and self._near(obj['centre_odometry'], [self.target['centre']], .04):
                self.target['centre'] = np.asarray(obj['centre_odometry'], float)
                self.target['yaw'] = obj['yaw_odometry']
                return

    def _on_table_near(self, xy, since_s):
        """Any object detected on the table within 4 cm of xy (odometry), in camera frames since since_s.
        Raw per-frame detections, not tracks (a lifted object can keep its track)."""
        surface = self._table_height()
        for frame in reversed(self.sensing.log):
            if frame['time_s'] < since_s:
                break
            x, y, yaw = frame['odom']
            c, sn = math.cos(yaw), math.sin(yaw)
            for obj in frame['objects']:
                bx, by, bz = obj['centre_base']
                centre = np.array([c * bx - sn * by + x, sn * bx + c * by + y])
                if np.linalg.norm(centre - np.asarray(xy[:2])) < .04 and bz < surface + .05:
                    return True
        return False

    def _frames_since(self, since_s):
        return sum(frame['time_s'] >= since_s for frame in self.sensing.log[-20:])

    # ------------------------------------------------------------------ poses
    def _spot_pose(self, height):
        centre = self._odometry_to_world(self.target['centre'])
        return np.array([centre[0], centre[1], self._odometry_to_world([0, 0, self._table_height()])[2] + height])

    def _hover_pose(self, height):
        """hover_m back along the tool axis from the spot: up and toward the robot."""
        return self._spot_pose(height) - self.settings.hover_m * self.grasp[:, 2]

    def _stow_in_base(self, sample):
        """Stow pose in the base frame: above the table on the left, keeping the grasp orientation."""
        s = self.settings
        rotation = self._base().rotation.T @ self._world_to_odometry(sample.position, sample.rotation)[1]
        position = self.follower.left_in_base.translation + np.r_[s.stow_offset_base_m, 0.]
        position[2] = self._table_height() + s.stow_height_m
        return pin.SE3(rotation, position)

    # ------------------------------------------------------------------ state machine
    def _enter(self, state, segment=None):
        self.state, self.state_t, self.segment = state, self.loop.plant.data.time, segment
        self.events.append((round(self.playback.time, 2), state))
        self.log(f'Pickup: {state} (lap t = {self.playback.time:.1f} s)')

    def _elapsed(self):
        return self.loop.plant.data.time - self.state_t

    @staticmethod
    def _resolve(x):
        return x() if callable(x) else x

    def _segment_sample(self, segment=None):
        start, end, duration = segment or self.segment
        a, da = _smooth(self._elapsed(), duration)
        return _blend(self._resolve(start), self._resolve(end), a, da), self._elapsed() >= duration

    def before_tick(self):
        s, loop, playback = self.settings, self.loop, self.playback
        if loop.fault is not None:
            return
        now = playback.time
        left = right = None
        state = self.state
        if state == 'watching':
            if self.paused_by == 'busy':
                playback.paused, self.paused_by = False, None
                self.log(f'Pickup: lap resumed at t = {now:.1f} s')
            if now >= s.not_before_s and loop.plant.data.time >= self.next_check:
                self.next_check = loop.plant.data.time + s.check_period_s
                obstacles = self._obstacles(now, exclude=self.placed)
                if obstacles and self._time_to_start(obstacles[0], now):
                    self._start_pick(obstacles[0])
        elif state in ('approach', 'descend', 'lift', 'stow', 'back_off', 'back_home'):
            if state == 'approach':
                self._refresh_target()
            left, done = self._segment_sample()
            if done:
                if state == 'approach':
                    self._enter('descend', (left, self._world_sample(self._spot_pose(s.grasp_height_m), self.grasp),
                                            s.descend_s))
                elif state == 'descend':
                    self.hold = left
                    self._enter('close')
                elif state == 'lift':
                    self.hold = left
                    self._enter('verify')
                elif state == 'stow':
                    self.held_in_base = self._stow_in_base(left)
                    self._enter('holding')
                elif state == 'back_off':
                    self._enter('back_home', (left, self._home, s.stow_s))
                else:
                    self._finish('missed')
        elif state == 'close':
            left = self.hold
            if self._elapsed() >= s.close_s:
                measured = loop.plant.read()['gripper_state']['left']      # the gripper's own encoders
                lifted = self._world_sample(left.position + [0., 0., s.lift_m], left.rotation)
                if measured == 'between':
                    self.log('Pickup: gripper stopped on something; lifting')
                    self._enter('lift', (left, lifted, s.lift_s))
                else:
                    self._give_up(left, f'gripper reads {measured!r}')
        elif state == 'verify':
            left = self.hold
            if self._elapsed() >= s.verify_s and (self._frames_since(self.state_t) >= 2 or self._elapsed() >= 4.):
                if self._on_table_near(self.target['centre'], self.state_t):
                    self._give_up(left, 'the camera still sees the object on the table')
                else:
                    self.log('Pickup: the object is off the table: holding it')
                    stow = self._stow_in_base(left)
                    self._enter('stow', (left, lambda: self._in_base_sample(stow), s.stow_s))
        elif state == 'holding':
            left = self._in_base_sample(self.held_in_base)
            if loop.plant.data.time >= self.next_check:
                self.next_check = loop.plant.data.time + s.check_period_s
                if s.put_back and self._hit_time(self.target['centre'], now, s.place_clearance_m) is None:
                    self._start_place()
        elif state in PLACING:
            left, right = self._placing(state)
        self._busy_pause(now)
        self._pick_pause(now)
        loop.gripper_request['left'] = GRIPPER.get(self.state)
        for side, sample in (('left', left), ('right', right)):
            if sample is None:
                continue
            loop.targets[side] = sample.pose
            if loop.target_derivatives is not None:
                twists, accelerations = loop.target_derivatives
                twists[side], accelerations[side] = sample.body_twist(), sample.body_acceleration()

    def _start_pick(self, obstacle):
        s = self.settings
        self.target = obstacle
        home = self._home()
        base_world = self.frame_rotation @ self._base().translation + self.origin
        reach = self._odometry_to_world(obstacle['centre']) - base_world
        self.grasp = grasp_rotation(obstacle['yaw'], reach, home.rotation[:, 1], self.frame_rotation, s.grasp_tilt_deg)
        self.log(f'Pickup: object at {np.round(obstacle["centre"][:2], 3).tolist()} (odometry) is in the path; '
                 f'the pad reaches it at lap t = {obstacle["hit_s"]:.1f} s')
        self._enter('approach', (home, lambda: self._world_sample(self._hover_pose(s.grasp_height_m), self.grasp),
                                 s.approach_s))

    def _give_up(self, left, why):
        s = self.settings
        self.log(f'Pickup: {why}: missed; backing off and leaving this object')
        self.ignored.append(self.target['centre'][:2].copy())
        self._enter('back_off', (left, self._world_sample(left.position - s.hover_m * left.rotation[:, 2],
                                                          left.rotation), s.lift_s))

    def _finish(self, how):
        self.done_count += how == 'placed'
        self.log(f'Pickup: object {how}; watching the path again')
        self.target = None
        self._enter('watching')

    # ------------------------------------------------------------------ putting down
    def _start_place(self):
        """The spot is wiped and out of the rest of the path: pause and back the base up to it."""
        s, loop, playback = self.settings, self.loop, self.playback
        now = playback.time
        playback.paused, self.paused_by = True, 'place'
        self.right_paused = self._world_sample(*loop.targets['right'])
        lifted = self._world_sample(self.right_paused.position + [0., 0., s.right_lift_m], self.right_paused.rotation)
        self.right_in_base = self._to_base(lifted)
        reference = playback.reference
        self.base_paused = np.asarray(reference(now) if reference is not None else loop.adapter.base_estimate_pose(), float)
        x, y, yaw = self.base_paused
        if reference is not None:
            ahead = np.asarray(reference(min(now + 1., playback.trajectory.duration)))[:2] - \
                np.asarray(reference(max(now - 1., 0.)))[:2]
        else:
            ahead = np.zeros(2)
        if np.linalg.norm(ahead) < 1e-3:
            ahead = np.array([-math.sin(yaw), math.cos(yaw)])     # the lap travels toward the base's left
        ahead /= np.linalg.norm(ahead)
        spot = self.target['centre']
        side = -math.sin(yaw) * (spot[0] - x) + math.cos(yaw) * (spot[1] - y)
        rate = -math.sin(yaw) * ahead[0] + math.cos(yaw) * ahead[1]      # change of side per metre along 'ahead'
        shift = float(np.clip((side - s.grasp_side_m) / max(rate, .2), -s.max_shift_m, s.max_shift_m))
        self.base_shifted = self.base_paused + np.r_[shift * ahead, 0.]
        self.log(f'Pickup: putting it down where it stood, {np.round(spot[:2], 3).tolist()}: pausing the lap at '
                 f't = {now:.1f} s, base backing {abs(shift):.2f} m along the table')
        self._enter('shift', (self._in_base_sample(self.held_in_base), lambda: self._in_base_sample(self.held_in_base),
                              s.shift_s))
        self.right_segment = (self.right_paused, lambda: self._in_base_sample(self.right_in_base), s.shift_s)

    def _base_reference(self, pose):
        options = self.playback.options
        self.loop.adapter.set_base_reference(np.asarray(pose, float), position_cost=options.base_reference_cost,
                                             yaw_cost=options.base_reference_yaw_cost)

    def _placing(self, state):
        s = self.settings
        a, _ = _smooth(self._elapsed(), s.shift_s)
        right = self._in_base_sample(self.right_in_base)
        if state == 'shift':
            self._base_reference(self.base_paused + a * (self.base_shifted - self.base_paused))
            right, _ = self._segment_sample(self.right_segment)
        elif state == 'unshift':
            self._base_reference(self.base_shifted + a * (self.base_paused - self.base_shifted))
            right, _ = self._segment_sample(self.right_segment)
        else:
            self._base_reference(self.base_shifted)
        if state == 'place_verify':
            left, done = self.hold, False
        else:
            left, done = self._segment_sample()
        if state == 'shift' and done:
            self._enter('place', (left, lambda: self._world_sample(self._hover_pose(s.place_height_m), self.grasp),
                                  s.approach_s + s.descend_s))
            self.place_phase = 'over'
        elif state == 'place' and done:
            if self.place_phase == 'over':
                self.place_phase = 'down'
                self._enter('place', (left, self._world_sample(self._spot_pose(s.place_height_m), self.grasp), s.descend_s))
            else:
                self.hold = left
                self._enter('release', (left, left, s.release_s))
        elif state == 'release' and done:
            self._enter('retreat', (left, self._world_sample(left.position - s.hover_m * left.rotation[:, 2],
                                                            left.rotation), s.lift_s))
        elif state == 'retreat' and done:
            self.hold = left
            self._enter('place_verify')
        elif state == 'place_verify':
            if self._elapsed() >= s.verify_s and (self._frames_since(self.state_t) >= 2 or self._elapsed() >= 4.):
                if self._on_table_near(self.target['centre'], self.state_t):
                    self.log('Pickup: the camera sees the object back on the table, out of the path')
                else:
                    self.log('Pickup: the camera does not see the object on the table at the spot (check the run)')
                self.placed.append(self.target['centre'].copy())
                self._enter('return', (left, self._home, s.stow_s))
        elif state == 'return' and done:
            self._enter('unshift', (self._home, self._home, s.shift_s))
            self.right_segment = (lambda: self._in_base_sample(self.right_in_base), self.right_paused, s.shift_s)
        elif state == 'unshift' and done:
            self.playback.paused, self.paused_by = False, None
            self.log(f'Pickup: lap resumed at t = {self.playback.time:.1f} s')
            self._finish('placed')
        return left, right

    # ------------------------------------------------------------------ pausing the lap
    def _pick_pause(self, now):
        """Hold the lap while the pad would reach the object before it is lifted."""
        s, playback = self.settings, self.playback
        if self.state in PICKING and self.target is not None:
            remaining = {'approach': s.pick_s, 'descend': s.pick_s - s.approach_s,
                         'close': s.close_s + s.lift_s + s.verify_s, 'lift': s.lift_s + s.verify_s,
                         'verify': s.verify_s}[self.state] - self._elapsed()
            if self.target['hit_s'] - now < max(remaining, 0.) + s.pause_margin_s and not playback.paused:
                playback.paused, self.paused_by = True, 'pick'
                self.log(f'Pickup: pausing the lap at t = {now:.1f} s until the object is lifted')
        elif self.paused_by == 'pick':
            playback.paused, self.paused_by = False, None
            self.log(f'Pickup: lap resumed at t = {now:.1f} s')

    def _busy_pause(self, now):
        """While the left hand is busy with one object, do not let the pad reach the next one. Not while
        holding: the pad has to move on for the held object's spot to clear."""
        s, playback = self.settings, self.playback
        if self.state in ('watching', 'holding') or self.state in PLACING or playback.paused:
            return
        if self.loop.plant.data.time < getattr(self, 'next_busy_check', 0.):
            return
        self.next_busy_check = self.loop.plant.data.time + s.check_period_s
        exclude = list(self.placed) + ([self.target['centre']] if self.target is not None else [])
        others = self._obstacles(now, exclude=exclude)
        if others and others[0]['hit_s'] - now < s.pick_s + s.pause_margin_s:
            playback.paused, self.paused_by = True, 'busy'
            self.log(f'Pickup: another object is close to the pad; pausing the lap at t = {now:.1f} s')

    def describe(self):
        if self.state == 'watching':
            return f'Pickup: watching the path ({self.done_count} moved out of it)'
        where = '' if self.target is None else f' object at {np.round(self.target["centre"][:2], 2).tolist()}'
        return f'Pickup: {self.state}{where}{"  (lap paused)" if self.playback.paused else ""}'
