#!/usr/bin/env bash
# Bring the robot home after a run was stopped partway. Uses the newest run of that kind (or --from), so
# don't move the robot by hand in between.
#
#   scripts/park.sh robot [--back 0.35] [--from runs/<folder>]
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?sim or robot}; shift
back=0.35 from=
while [ $# -gt 0 ]; do
  case $1 in --back) back=$2 ;; --from) from=$2 ;; *) echo "unknown argument $1" >&2; exit 2 ;; esac
  shift 2
done
[ -n "$from" ] || from=$(ls -td runs/${mode}_*/ | head -n 1)
case $from in *_park_*) echo "$from is itself a park run; its start is not home. Pass --from, or move the robot by hand." >&2; exit 1 ;; esac
mkdir -p runs
.venv/bin/python scripts/make_park.py "$from" --back "$back" --output runs/park.yaml
echo "Check that backing $back m straight and driving back to the start is clear."
exec scripts/robot_run.sh "$mode" runs/park.yaml
