"""A trajectory run can lower the lift before the carry startup; everything then locks the reached height."""
import sys
import time
from pathlib import Path

import pytest

from hexfellow_deploy.workspace import activate

ROOT = activate(Path(__file__).resolve().parents[1])
DEPLOYMENT = Path('configs/hardware/wbik_robot/desktop.yaml')
TRAJECTORY = ROOT/'configs/trajectories/robot_wipe_still.yaml'
SHORT = {'name': 'short', 'frame': 'start', 'options': {'idle_arm': 'hold_in_base'},
         'hands': {'left': 'hold', 'right': [{'type': 'hold', 'duration': .5},
                   {'type': 'line', 'by': [.1, 0., 0.], 'duration': 2.}, {'type': 'hold', 'duration': .5}]}}


class Built(Exception):
    pass


@pytest.mark.parametrize('flags,expected', [
    (['--trajectory', str(TRAJECTORY), '--startup-lift-m', '.3'], .3),
    (['--trajectory', str(TRAJECTORY)], None),
    (['--trajectory', str(TRAJECTORY), '--startup-lift-m', '.425'], SystemExit),
    (['--trajectory', str(TRAJECTORY), '--startup-lift-m', 'nan'], SystemExit),
    (['--hold-only', '--startup-lift-m', '.3'], SystemExit)])
def test_cli_passes_a_validated_lift_height_only_with_a_trajectory(tmp_path, monkeypatch, flags, expected):
    from hexfellow_deploy import cli
    captured = {}
    def build(*args, **kwargs):
        captured.update(kwargs)
        raise Built
    monkeypatch.setattr(cli, 'build', build)
    monkeypatch.setattr(sys, 'argv', ['cli', '--no-camera', '--output', str(tmp_path/'out'), *flags])
    with pytest.raises(SystemExit if expected is SystemExit else Built):
        cli.main()
    if expected is not SystemExit:
        assert captured['startup_lift_m'] == expected


@pytest.mark.parametrize('lift', [None, .25])
def test_trajectory_build_selects_the_startup_lift_and_keeps_the_carry(monkeypatch, lift):
    import hydra.utils
    from hexfellow_deploy import manager
    from hexfellow_deploy.runtime.utils import config_utils
    from hexfellow_deploy.cli import build
    monkeypatch.setattr(config_utils, 'build_topic_registry', lambda topics: {})
    monkeypatch.setattr(config_utils, 'register_topic_resolver', lambda topics: None)
    monkeypatch.setattr(hydra.utils, 'instantiate', lambda spec: spec)
    monkeypatch.setattr(manager, 'InterfaceManager', lambda **kwargs: None)
    config, _, _ = build(ROOT/'configs/simulation.yaml', [f'deployment_config={DEPLOYMENT}'], camera=False,
                         trajectory=TRAJECTORY, startup_lift_m=lift)
    assert config.interface.backend.startup_lift_m == lift
    assert config.interface.control.startup_carry
    with pytest.raises(ValueError):
        build(ROOT/'configs/simulation.yaml', [], camera=False, trajectory=TRAJECTORY, startup_lift_m=.425)


def _run(plant, executor, contract, measured, *, step, seconds):
    from hexfellow_deploy.actuation import encode_mit
    from hexfellow_deploy.robot.joints import LIFT
    from hexfellow_deploy.control.startup_pose import DEFAULT_STARTUP_POSE, load_ik_pose
    executor.start_carry(load_ik_pose(DEFAULT_STARTUP_POSE), measured)
    executor.start_trajectory(SHORT)
    modes, lifts = set(), set()
    for sequence in range(1, int(seconds/executor.dt)):
        command, diagnostic = executor.tick(measured)
        result = executor.ik.last_result
        frame = dict(sequence=sequence, created_s=result.mit.timestamp_s, measured=measured,
                     received=dict.fromkeys(('left', 'right', 'theta', 'base'), measured['timestamp_s']),
                     command=command, mit=encode_mit(result.mit),
                     reference_velocity={n: float(result.velocity[i]) for n, i in executor.ik.indices.items()})
        contract.accept(frame, measured)
        contract.check(measured)
        plant.submit(sequence, command, result.mit)
        measured = step(sequence)
        modes.add(diagnostic['mode'])
        lifts.add(command['joint_positions'][LIFT])
        if diagnostic['mode'] == 'trajectory' and executor.trajectory.finished:
            break
    assert {'startup_carry', 'trajectory'} <= modes and executor.trajectory.finished
    return lifts, measured


def _setup(monkeypatch, tmp_path, initial_lift, realtime):
    from hexfellow_deploy.sim import scene_config
    from hexfellow_deploy.robot.joints import LIFT
    from hexfellow_deploy.simulation import SimulationPlant
    from hexfellow_deploy.actuation import deployment, StreamContract
    from hexfellow_deploy.workspace import build_shared_executor
    original = scene_config.load_scene
    def scene(path):
        loaded = original(path)
        loaded.data['robot']['initial_joints'][LIFT] = initial_lift
        return loaded
    monkeypatch.setattr(scene_config, 'load_scene', scene)
    _, _, profile, metadata = deployment(ROOT, DEPLOYMENT)
    executor = build_shared_executor(metadata, .01)
    assert executor.whole_body
    plant = SimulationPlant(ROOT/'configs/scenes/apple_on_table.yaml', tmp_path, profile=profile,
                            effort_limits=metadata['effort_limits_nm'], realtime=realtime,
                            lift_speed_limit_m_s=metadata['velocity_bounds'][LIFT])
    executor.ik.odometry_provider = lambda measured: plant.read_odometry()
    clock = time.monotonic if realtime else lambda: plant.read()['timestamp_s']
    return plant, executor, StreamContract(.1, .1, metadata=metadata, clock=clock)


@pytest.mark.parametrize('lift', [.15, .40])
def test_whole_body_carry_and_trajectory_hold_a_lowered_lift(monkeypatch, tmp_path, lift):
    from hexfellow_deploy.robot.joints import LIFT
    plant, executor, contract = _setup(monkeypatch, tmp_path, lift, realtime=False)
    try:
        plant.acquire()
        seed = plant.read()
        contract.seed(seed)
        assert contract.locked_lift_position == pytest.approx(lift, abs=1e-6)
        executor.ik.initialize_reference(seed, stationary_reference=True)
        lifts, final = _run(plant, executor, contract, seed, step=lambda _: plant.advance(executor.dt), seconds=40.)
        assert lifts == {contract.locked_lift_position}
        assert abs(final['joint_positions'][LIFT]-lift) < .002
    finally:
        plant.close()


def test_realtime_startup_lift_from_the_top_then_carry_and_trajectory(monkeypatch, tmp_path):
    from hexfellow_deploy.robot.joints import LIFT
    plant, executor, contract = _setup(monkeypatch, tmp_path, .422, realtime=True)
    try:
        plant.acquire(startup_lift_m=.3)
        assert plant.startup_lift_report['phase'] == 'complete' and plant.max_lift_speed < .026
        seed = plant.read()
        contract.seed(seed)
        assert contract.locked_lift_position == pytest.approx(.3, abs=.001)
        executor.ik.control_clock = time.monotonic
        executor.ik.initialize_reference(seed, stationary_reference=True)
        def step(sequence):
            while plant.acknowledgement(sequence) is None:
                time.sleep(.0005)
            time.sleep(executor.dt)
            return plant.read()
        lifts, final = _run(plant, executor, contract, seed, step=step, seconds=40.)
        assert lifts == {contract.locked_lift_position}
        assert abs(final['joint_positions'][LIFT]-.3) < .002
    finally:
        plant.close()
