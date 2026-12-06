import hashlib

from hexfellow_deploy.robotics.paths import PROJECT_ROOT
from hexfellow_deploy.robotics.control.robot_model import load_robot_model


def reference(name):
    path = f"config/control/robot_models/{name}.json"
    return dict(path=path, sha256=hashlib.sha256((PROJECT_ROOT / path).read_bytes()).hexdigest())


def test_single_tcp_applies_to_both_arms():
    model = load_robot_model(reference("maver-x4-gp80-fixed-v1"))
    assert model.tcp_offset_m["left"] == model.tcp_offset_m["right"] == (0.02348191, 0.0, 0.189)


def test_umi_model_has_its_own_tcp_per_arm():
    model = load_robot_model(reference("maver-x4-umi-v1"))
    assert model.tcp_offset_m["right"] == (0.02348191, 0.0, 0.189)
    assert model.tcp_offset_m["left"] == (0.0432, 0.0, 0.255)
