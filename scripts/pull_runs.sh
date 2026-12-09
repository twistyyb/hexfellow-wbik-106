#!/usr/bin/env bash
# Copy the robot desktop's run folders (logs, videos, sensing evidence, exports) to this computer, since runs/
# is not in git. Only new or changed files are copied, so it is safe to repeat.
#
#   scripts/pull_runs.sh [destination, default runs-desktop/]
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${1:-runs-desktop}
mkdir -p "$dest"
rsync -a --partial --info=progress2 --exclude 'panel.log' brybry@192.168.123.110:hexfellow-wbik-106/runs/ "$dest"/
