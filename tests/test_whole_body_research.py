"""The research binding accepts the base-enabled whole-body profile and nothing else with a base."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from hexfellow_deploy.robotics.hardware import highspeed_trial
from hexfellow_deploy.robotics.hardware.x7 import HardwareSafetyError


def bound(tmp_path, monkeypatch, profile):
    code = tmp_path/'src/hexfellow_deploy/controller.py'
    code.parent.mkdir(parents=True, exist_ok=True)
    code.write_text('owned source\n')
    mapping = tmp_path/'mapping.json'
    mapping.write_text('{}')
    release = tmp_path/'release.json'
    release.write_text(json.dumps(dict(
        profile_id=profile.profile_id, profile_sha256=profile.sha256,
        authorization='operator_requested_research_trial', hardware_qualified=False,
        runtime_sha256=hashlib.sha256(mapping.read_bytes()).hexdigest(),
        source_sha256={str(code.relative_to(tmp_path)): hashlib.sha256(code.read_bytes()).hexdigest()})))
    monkeypatch.setattr(highspeed_trial, 'REPOSITORY_ROOT', tmp_path)
    return code, release, mapping


def profile(profile_id, schema_version, base):
    return SimpleNamespace(profile_id=profile_id, schema_version=schema_version, base_control_enabled=base,
                           lift_velocity_m_s=.24, sha256='profile-hash')


def test_whole_body_profile_with_base_is_accepted_and_still_source_bound(tmp_path, monkeypatch):
    whole_body = profile('x7-gp80-whole-body-sim-v3', 24, True)
    code, release, mapping = bound(tmp_path, monkeypatch, whole_body)
    highspeed_trial.require_research_release(whole_body, release, mapping)
    code.write_text('changed source\n')
    with pytest.raises(HardwareSafetyError, match='binding mismatch'):
        highspeed_trial.require_research_release(whole_body, release, mapping)


@pytest.mark.parametrize('candidate', [
    profile('x7-gp80-whole-body-sim-v2', 24, True),
    profile('x7-gp80-whole-body-sim-v3', 24, False),
    profile(highspeed_trial.HIGHSPEED_PROFILE, 23, True),
])
def test_other_base_settings_are_rejected(tmp_path, monkeypatch, candidate):
    _, release, mapping = bound(tmp_path, monkeypatch, candidate)
    with pytest.raises(HardwareSafetyError, match='binding mismatch'):
        highspeed_trial.require_research_release(candidate, release, mapping)
