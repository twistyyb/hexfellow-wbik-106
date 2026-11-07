"""Whole-body scoping runs: MaverX4PinkController in planar mode on scripted bimanual targets.

Uses simulator-truth base pose unless a scenario corrupts it. Not a benchmark: no gates, no held-out set.
Use --lift-damping 270: the scene lift is underdamped and otherwise trips false overspeed stops. See docs/KNOWN_ISSUES.md.
Run from repo root:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/whole_body_scenarios.py OUTDIR [--lift-servo | --lift-damping NS_PER_M] [--timestep S] profile [profile...]
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
import json, sys, tempfile, time, traceback
from pathlib import Path
import qpsolvers  # noqa: F401  required import order
import numpy as np, mujoco, pinocchio as pin
from hexfellow_deploy.robotics.control.motion_profile import controller_config_for_profile
from hexfellow_deploy.robotics.control.ik import MaverX4PinkController
from hexfellow_deploy.robotics.control.ik_core import TCP_FRAMES
from hexfellow_deploy.robotics.scene.builder import build_tabletop_scene
from hexfellow_deploy.simulation import LiftPositionServo
from hexfellow_deploy.robot.joints import LIFT


def smooth(t, T):
    a = np.clip(t / T, 0., 1.)
    return a * a * a * (a * (6 * a - 15) + 10)


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def forward(d, T):
    def f(side, pose, t):
        p = pose.copy(); p.translation = pose.translation + [d * smooth(t, T), 0, 0]; return p
    return f


def sideways(d, T):
    def f(side, pose, t):
        p = pose.copy(); p.translation = pose.translation + [0, d * smooth(t, T), 0]; return p
    return f


def spread(d, ahead, T):
    def f(side, pose, t):
        sign = 1. if side == 'left' else -1.
        p = pose.copy(); p.translation = pose.translation + [ahead * smooth(t, T), sign * d * smooth(t, T), 0]; return p
    return f


def orbit(angle, T, center=(0., 0.)):
    """Rotate both targets rigidly about a vertical axis through the initial base center."""
    def f(side, pose, t):
        R = rz(angle * smooth(t, T)); c = np.array([*center, 0.])
        p = pose.copy(); p.translation = c + R @ (pose.translation - c); p.rotation = R @ pose.rotation; return p
    return f


def reversal(d, T):
    def f(side, pose, t):
        s = smooth(t, T / 2) - smooth(t - T / 2, T / 2)
        p = pose.copy(); p.translation = pose.translation + [d * s, 0, 0]; return p
    return f


def carry_lateral(d, wiggle, T):
    """Common motion ahead while the right hand also draws a sine: hands need independent motion."""
    def f(side, pose, t):
        p = pose.copy(); p.translation = pose.translation + [d * smooth(t, T), 0, 0]
        if side == 'right':
            p.translation = p.translation + [0, 0, wiggle * np.sin(2 * np.pi * t * 4 / T) * (t < T)]
        return p
    return f


SCENARIOS = {
    'forward_1m_6s': (forward(1., 6.), 6., {}),
    'forward_3m_12s': (forward(3., 12.), 12., {}),
    'forward_1m_2s_fast': (forward(1., 2.), 2., {}),
    'sideways_1m_6s': (sideways(1., 6.), 6., {}),
    'orbit_90deg_6s': (orbit(np.pi / 2, 6.), 6., {}),
    'spread_hands_0p3m': (spread(.3, .5, 6.), 6., {}),
    'reversal_0p6m_3s': (reversal(.6, 3.), 3., {}),
    'carry_plus_right_sine': (carry_lateral(1., .05, 6.), 6., {}),
    'odometry_2pct_error': (forward(1., 6.), 6., {'scale': 1.02}),
    'odometry_100ms_delay': (forward(1., 6.), 6., {'delay_s': .1}),
    'odometry_5mm_noise': (forward(1., 6.), 6., {'noise_m': .005}),
}


def run(profile, scene, name, lift_servo=False, lift_damping=None):
    target, T, corrupt = SCENARIOS[name]
    config = controller_config_for_profile(profile)
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'home')
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    c = MaverX4PinkController(model, config=config)
    if lift_damping is not None:
        # Scene lift: kp 1200 N/m, damping 45 N s/m, about 15 kg carried, so zeta is about 0.17.
        model.dof_damping[model.jnt_dofadr[model.actuator_trnid[c._mj_upper_actuator_ids[0], 0]]] = lift_damping
    servo = None
    if lift_servo:
        # The default plant's bounded-velocity lift model (simulation.py:14) instead of the scene's plain position actuator.
        # This scene gives the lift actuator a zero force range; use the plant's 1800 N budget (simulation.py:14 comment).
        model.actuator_forcerange[c._mj_upper_actuator_ids[0]] = (-1800., 1800.)
        servo = LiftPositionServo(model, data, mujoco, LIFT, float(c.model.velocityLimit[3]))
    q0 = c.measured_configuration(data)
    c.configuration.update(q0)
    start = {s: c.configuration.get_transform_frame_to_world(f).copy() for s, f in TCP_FRAMES.items()}
    sites = {s: f for s, f in TCP_FRAMES.items()}
    site_ids = {s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f) for s, f in sites.items()}
    c.reset(q0, start, measured_velocity=c.measured_velocity(data),
            measured_gripper_positions=c.measured_gripper_positions(data), state_timestamp=float(data.time))
    steps = round(config.control_dt / model.opt.timestep)
    dt = config.control_dt
    total = T + 3.
    rng = np.random.default_rng(0)
    errs, oerrs, solves, base, arm_q, lift = [], [], [], [], [], []
    delay_buf = []
    fault = None
    stop = None
    delay_n = round(corrupt.get('delay_s', 0.) / dt)
    for i in range(int(total / dt)):
        t = i * dt
        targets = {s: target(s, start[s], t) for s in start}
        q, v = c.measured_configuration(data), c.measured_velocity(data)
        true_base = q[:3].copy()
        delay_buf.append(true_base.copy())
        if 'scale' in corrupt:
            q[:2] = q0[:2] + corrupt['scale'] * (q[:2] - q0[:2])
        if delay_n:
            q[:3] = delay_buf[max(0, len(delay_buf) - 1 - delay_n)]
        if 'noise_m' in corrupt:
            q[:2] = q[:2] + rng.normal(0., corrupt['noise_m'], 2)
        began = time.perf_counter()
        try:
            cmd = c.step(q, targets, measured_velocity=v, measured_gripper_positions=c.measured_gripper_positions(data),
                         state_timestamp=float(data.time))
            solves.append(time.perf_counter() - began)
            if cmd.diagnostics.fault or not cmd.executable:
                fault = f't={t:.2f} {cmd.diagnostics.fault} / {cmd.diagnostics.status}'
                break
            c.apply_command(data, cmd)
        except Exception as error:
            fault = f't={t:.2f} {type(error).__name__}: {str(error)[:140]}'
            break
        if servo is not None:
            servo.target = float(cmd.positions[3])
            # apply_command wrote gravity into the lift bias; the servo supplies its own, so clear it.
            model.actuator_biasprm[servo.actuator, 0] = 0.
        for _ in range(steps):
            if servo is not None:
                servo.step(data, model.opt.timestep)
            mujoco.mj_step(model, data)
        tq = c.measured_configuration(data)
        base.append(tq[:3].copy()); lift.append(tq[3]); arm_q.append(tq[4:].copy())
        e, o = 0., 0.
        for s in start:
            xpos = data.site_xpos[site_ids[s]]
            xmat = data.site_xmat[site_ids[s]].reshape(3, 3)
            e = max(e, float(np.linalg.norm(xpos - targets[s].translation)))
            o = max(o, float(np.degrees(np.linalg.norm(pin.log3(targets[s].rotation.T @ xmat)))))
        errs.append(e); oerrs.append(o)
        if c._stop_requested and stop is None:
            stop = f't={t:.2f} {c._stop_reason}'
    out = dict(profile=profile, scenario=name, allocator=config.allocator.mode, dt=dt, ticks=len(errs),
               planned_ticks=int(total / dt), fault=fault, stop=stop, lift_model='bounded_servo' if lift_servo else 'scene_position_actuator')
    if len(errs) > 1:
        base = np.asarray(base); arm_q = np.asarray(arm_q); lift = np.asarray(lift); skip = int(.2 / dt)
        v_base = np.diff(base[:, :2], axis=0) / dt
        hold = errs[-int(1. / dt):] if fault is None else [float('nan')]
        out.update(peak_err_mm=1e3 * max(errs[skip:] or errs), rms_err_mm=1e3 * float(np.sqrt(np.mean(np.square(errs)))),
                   final_err_mm=1e3 * float(np.mean(hold)), peak_rot_deg=max(oerrs[skip:] or oerrs),
                   base_path_m=float(np.sum(np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1))),
                   base_final=[round(float(x), 3) for x in base[-1]], peak_base_v=float(np.max(np.linalg.norm(v_base, axis=1))),
                   lift_range_mm=1e3 * float(np.ptp(lift)), arm_path_rad=float(np.sum(np.abs(np.diff(arm_q, axis=0)))),
                   solve_ms_median=1e3 * float(np.median(solves)), solve_ms_p99=1e3 * float(np.percentile(solves, 99)))
    return out


def main():
    out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    args = sys.argv[2:]
    lift_servo = '--lift-servo' in args
    args = [a for a in args if a != '--lift-servo']
    lift_damping = None
    if '--lift-damping' in args:
        i = args.index('--lift-damping'); lift_damping = float(args[i + 1]); del args[i:i + 2]
    timestep = .002
    if '--timestep' in args:
        i = args.index('--timestep'); timestep = float(args[i + 1]); del args[i:i + 2]
    filename = f'planar_scenarios_dt{round(1 / timestep)}.json' if timestep != .002 else 'planar_scenarios_lift_servo.json' if lift_servo else 'planar_scenarios_lift_damped.json' if lift_damping else 'planar_scenarios.json'
    for profile in args:
        config = controller_config_for_profile(profile)
        with tempfile.TemporaryDirectory() as tmp:
            scene = build_tabletop_scene(Path(tmp) / f'{profile}.xml', include_box=False, include_trashcan=False,
                                         include_table=False, dynamic_table=False, dynamic_box=False, object_ids=[], timestep=timestep,
                                         base_mode='planar', base_config=config.base, preserve_fixed_inertias=True)
            for name in SCENARIOS:
                try:
                    r = run(profile, scene, name, lift_servo, lift_damping)
                except Exception as error:
                    r = dict(profile=profile, scenario=name, fault=f'SETUP {type(error).__name__}: {str(error)[:200]}')
                    traceback.print_exc()
                results.append(r)
                print(json.dumps(r), flush=True)
                (out_dir / filename).write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
