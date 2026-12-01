"""Re-sign the lab robot's research binding for the code checked out here, with the owner's permission.

Copies configs/hardware/lab_robot/ into a new folder under configs/local/ (git-ignored) and rewrites only
its research_release.json: source hashes for every bound file plus all src/hexfellow_deploy/**/*.py, and a
rebinding record of what changed, following the owner's own rebinding entries. Profile, mapping, gains,
limits, calibration, authorization and hardware_qualified are copied unchanged. Opens no devices.

  .venv/bin/python scripts/rebind_research.py wbik --reason "whole-body wiping research runs"
  then preflight with --set deployment_config=configs/local/wbik/desktop.yaml
"""
import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'configs/hardware/lab_robot'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rebind(name, reason):
    output = ROOT / 'configs/local' / name
    if output.exists():
        raise SystemExit(f'{output} exists; pick a new name (bindings are never overwritten)')
    release = json.loads((SOURCE / 'research_release.json').read_text())
    paths = set(release['source_sha256']) | {str(p.relative_to(ROOT)) for p in (ROOT / 'src/hexfellow_deploy').rglob('*.py')}
    hashes = {p: sha(ROOT / p) for p in sorted(paths)}
    previous = release['source_sha256']
    changed = sorted(p for p in hashes if previous.get(p) != hashes[p])
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    release['source_sha256'] = hashes
    release[f'{name}_rebinding'] = dict(
        at=datetime.datetime.now(datetime.timezone.utc).isoformat(), commit=commit, reason=reason,
        previous_binding_sha256=sha(SOURCE / 'research_release.json'),
        changed_or_added_sources=changed, hardware_qualified=False, physical_validation_performed=False,
        note='Profile, mapping, gains, limits, calibration and authorization unchanged from configs/hardware/lab_robot.')
    shutil.copytree(SOURCE, output)
    deployment = output / 'desktop.yaml'
    deployment.write_text(deployment.read_text().replace('cameras: ../cameras.yaml', 'cameras: ../../hardware/cameras.yaml'))
    (output / 'research_release.json').write_text(json.dumps(release, indent=2) + '\n')
    return output, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('name', help='new folder name under configs/local/')
    parser.add_argument('--reason', required=True)
    args = parser.parse_args()
    output, changed = rebind(args.name, args.reason)
    print(f'Wrote {output}/research_release.json: {len(changed)} files changed or added since the lab binding')
    for path in changed:
        print(f'  {path}')


if __name__ == '__main__':
    main()
