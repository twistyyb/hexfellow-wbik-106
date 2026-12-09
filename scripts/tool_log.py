"""Keep a record of every hardware tool session (camera sensing, calibration, object detection) that is not
part of a robot_run.sh run folder.

    from tool_log import tool_session
    if __name__ == '__main__':
        with tool_session('sense_table'):
            main()

Creates runs/tools/<time>_<name>/ with console.log (everything printed, errors included), invocation.json (command
line, git commit, whether the code had uncommitted changes, host) and result.json (ok or the error), and copies in
the files named by --out / --output (and a sibling <stem>_evidence folder), so a later run can't overwrite them.
Set HEXFELLOW_NO_TOOL_LOG=1 to skip it (scripts/sense_and_plan.py does, as the run folder keeps those files).
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class _Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _git(*args):
    try:
        return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ''


class tool_session:
    def __init__(self, name):
        self.name = name
        self.folder = None

    def __enter__(self):
        if os.environ.get('HEXFELLOW_NO_TOOL_LOG'):
            return self
        self.folder = ROOT / 'runs' / 'tools' / f"{time.strftime('%Y%m%d_%H%M%S')}_{self.name}_{os.getpid()}"
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / 'invocation.json').write_text(json.dumps(dict(
            tool=self.name, argv=sys.argv, cwd=os.getcwd(), host=socket.gethostname(), started_wall_s=time.time(),
            commit=_git('rev-parse', 'HEAD'), dirty=bool(_git('status', '--porcelain', '--untracked-files=no')),
            uncommitted_diff_lines=len(_git('diff', 'HEAD').splitlines())), indent=2) + '\n')
        self.log = (self.folder / 'console.log').open('w')
        self.streams = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(sys.stdout, self.log), _Tee(sys.stderr, self.log)
        return self

    def __exit__(self, kind, error, tb):
        if self.folder is None:
            return False
        sys.stdout, sys.stderr = self.streams
        status = 'ok'
        if kind is SystemExit and error.code in (None, 0):
            status = 'ok'
        elif kind is not None:
            status = 'interrupted' if kind is KeyboardInterrupt else f'error: {kind.__name__}: {error}'
            self.log.write(''.join(traceback.format_exception(kind, error, tb)))
        self.log.close()
        for flag in ('--out', '--output'):
            if flag in sys.argv[:-1]:
                path = Path(sys.argv[sys.argv.index(flag) + 1])
                for source in (path, path.with_name(path.stem + '_evidence')):
                    if source.is_dir():
                        shutil.copytree(source, self.folder / source.name, dirs_exist_ok=True)
                    elif source.is_file():
                        shutil.copy2(source, self.folder / source.name)
        (self.folder / 'result.json').write_text(json.dumps(dict(status=status, ended_wall_s=time.time())) + '\n')
        print(f'session record: {self.folder}', file=sys.stderr)
        return False
