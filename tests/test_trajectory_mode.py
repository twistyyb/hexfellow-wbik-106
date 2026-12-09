"""The runtime executor plays a trajectory through the whole-body IK, with the deployment's base caps."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hexfellow_deploy.workspace import activate

WORKSPACE = activate(Path(__file__).resolve().parents[1])

from hexfellow_deploy.control.executor import PoseExecutor
from hexfellow_deploy.robot.assembly import load_assembly
from hexfellow_deploy.robot.kinematics import Kinematics


def _script():
    spec = importlib.util.spec_from_file_location("mac_interactive_ik", WORKSPACE / "scripts/mac_interactive_ik.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_executor_drives_the_base_along_a_trajectory_within_the_deployment_caps(tmp_path):
    script = _script()
    make_adapter, plant, dt = script.build(tmp_path, script.WHOLE_BODY_PROFILE, "nominal", whole_body=True)
    kinematics = Kinematics(script.URDF, load_assembly(script.ASSEMBLY))
    caps = {"mobile_base_x": .4, "mobile_base_y": .4, "mobile_base_yaw": .25}
    document = {"name": "step", "hands": {"right": [{"type": "line", "by": [0.3, 0., 0.], "duration": 8.},
                                                    {"type": "hold", "duration": 1.}], "left": "hold"},
                "options": {"idle_arm": "hold_in_base"}}
    try:
        executor = PoseExecutor(kinematics, dt=dt, controller_config=tmp_path / "controller.yaml",
                                runtime_velocity_bounds=caps)
        assert executor.whole_body
        with pytest.raises(ValueError, match="fixed-base only"):
            executor.scan_pulse([0.1, 0.], 0., script.packet(plant.read()))
        executor.ik.odometry_provider = lambda measured: plant.read_odometry()
        executor.ik.initialize_reference(script.packet(plant.read()), stationary_reference=True)
        executor.start_trajectory(document)
        commands, sequence = [], 0
        while not (executor.trajectory.finished and sequence * dt > 10.):
            command, diagnostic = executor.tick(script.packet(plant.read()))
            assert diagnostic["mode"] == "trajectory"
            sequence += 1
            plant.submit(sequence, command, executor.ik.last_result.mit)
            plant.advance(dt)
            commands.append(command["base_velocity_body"])
        commands = np.asarray(commands)
        assert np.max(np.linalg.norm(commands[:, :2], axis=1)) <= .4 + 1e-9
        assert np.max(np.abs(commands[:, 2])) <= .25 + 1e-9
        assert plant.read_odometry()["odom"][0] > 0.1
    finally:
        plant.close()
