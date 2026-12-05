"""Re-sign the robot research binding for the code checked out here, with the owner's permission.

Copies a robot config folder (default configs/hardware/lab_robot/, the owner's arm-only config; or
configs/hardware/wbik_robot/, the same with the base enabled for the whole-body profile) into a new folder
under configs/local/ (git-ignored) and writes its research_release.json from the owner's lab binding:
source hashes for every bound file plus all src/hexfellow_deploy/**/*.py, the selected profile and mapping
hashes, and a rebinding record of what changed, following the owner's own rebinding entries. Gains, limits,
calibration, authorization and hardware_qualified are unchanged. Opens no devices.

  .venv/bin/python scripts/rebind_research.py wbik --reason "whole-body wiping research runs"
  .venv/bin/python scripts/rebind_research.py wbik_base --source configs/hardware/wbik_robot --reason "..."
  then preflight with --set deployment_config=configs/local/<name>/desktop.yaml
"""
import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'configs/hardware/lab_robot'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rebind(name, reason, source=LAB):
    from hexfellow_deploy.robotics.control.motion_profile import load_motion_profile
    source = Path(source).resolve()
    output = ROOT / 'configs/local' / name
    if output.exists():
        raise SystemExit(f'{output} exists; pick a new name (bindings are never overwritten)')
    release = json.loads((LAB / 'research_release.json').read_text())
    profile = load_motion_profile(yaml.safe_load((source / 'controller.yaml').read_text())['motion_profile'])
    paths_profile = f'robot_resources/config/control/motion_profiles/{profile.profile_id}.yaml'
    release['profile_id'], release['profile_sha256'] = profile.profile_id, profile.sha256
    release['runtime_sha256'] = sha(source / 'mapping.json')
    paths = (set(release['source_sha256']) | {str(p.relative_to(ROOT)) for p in (ROOT / 'src/hexfellow_deploy').rglob('*.py')}
             | {paths_profile} | {str(p.relative_to(ROOT)) for p in source.iterdir() if p.name != 'research_release.json'})
    hashes = {p: sha(ROOT / p) for p in sorted(paths)}
    previous = release['source_sha256']
    changed = sorted(p for p in hashes if previous.get(p) != hashes[p])
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    release['source_sha256'] = hashes
    release[f'{name}_rebinding'] = dict(
        at=datetime.datetime.now(datetime.timezone.utc).isoformat(), commit=commit, reason=reason,
        source_config=str(source.relative_to(ROOT)), profile_id=profile.profile_id,
        base_control_enabled=json.loads((source / 'mapping.json').read_text()).get('base_control_enabled'),
        previous_binding_sha256=sha(LAB / 'research_release.json'),
        changed_or_added_sources=changed, hardware_qualified=False, physical_validation_performed=False,
        note='Gains, limits, calibration and authorization unchanged from configs/hardware/lab_robot.')
    shutil.copytree(source, output, ignore=shutil.ignore_patterns('research_release.json'))
    deployment = output / 'desktop.yaml'
    deployment.write_text(deployment.read_text().replace('cameras: ../cameras.yaml', 'cameras: ../../hardware/cameras.yaml'))
    (output / 'research_release.json').write_text(json.dumps(release, indent=2) + '\n')
    return output, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('name', help='new folder name under configs/local/')
    parser.add_argument('--reason', required=True)
    parser.add_argument('--source', default=LAB, help='robot config folder to copy (default configs/hardware/lab_robot)')
    args = parser.parse_args()
    output, changed = rebind(args.name, args.reason, args.source)
    print(f'Wrote {output}/research_release.json: {len(changed)} files changed or added since the lab binding')
    for path in changed:
        print(f'  {path}')


if __name__ == '__main__':
    main()
