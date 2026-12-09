import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from hexfellow_deploy.umi_gripper import config, grip  # noqa: E402


def run(tmp_path, hold):
    cfg = config.DriverConfig.load(None, state_dir=str(tmp_path), grip=True, grip_force_max_n=3.0, grip_overforce_hold=hold)
    g = grip.Grip(cfg, lambda: (18., 18.))
    fault, goal_offsets = None, []
    for i in range(20):                      # 0.5 s of 40 ms cycles at 18 N, jaw 15.9 deg, fingers meet at 5 deg
        offset, fault = g.update(i * .04, 15.9, 5., 10., goal_op=14.)
        goal_offsets.append(offset)
        if fault:
            break
    return g, fault


def test_default_faults_on_a_tip_force_over_the_limit(tmp_path):
    _, fault = run(tmp_path, False)
    assert fault and 'tip force' in fault


def test_hold_mode_counts_it_as_a_grip_and_caps_the_squeeze_instead(tmp_path):
    g, fault = run(tmp_path, True)
    assert fault is None and g.contact
    assert g.depth_cap < 1.0          # pulled back toward grip_force_max_n
