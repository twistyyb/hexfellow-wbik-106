"""Mandatory gripper logs (Hunter, 2026-11-29). The original also pushed a row per run to its own repository on
GitHub; that is removed here.

- `write_info`: run_info.json beside a run's logs (computer, operator, command, commit). Written at connect.
- `problem`: why torque may not go on (a log that is not open or does not write, or a full disk), or None. The driver
  refuses torque on with it. A log that fails DURING a run is announced, and the next startup refuses: every fault
  releases, so stopping there would drop what is held.

The raw logs (about 1 MB a minute) stay in the run folder. Standard library only.
"""
import getpass
import json
import os
import shutil
import socket
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
MIN_FREE_BYTES = 500 * 1000 * 1000


def _git(repo, *args, env=None, data=None, timeout=60, strict=False):
    r = subprocess.run(["git", "-C", repo, *args], input=data, capture_output=True, timeout=timeout,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0", **(env or {})})
    if r.returncode:
        raise RuntimeError(f"git {args[0]}: {r.stderr.decode(errors='replace').strip()[-300:]}")
    return r.stdout.decode() if strict else r.stdout.decode(errors="replace")


def _quiet(f, default=""):
    try:
        return f()
    except Exception:
        return default


def computer(root: str = REPO) -> str:
    """This computer's name, kept in runs/umi_gripper/.computer: macOS changes gethostname() with the network."""
    path = os.path.join(root, "runs", "umi_gripper", ".computer")
    name = _quiet(lambda: open(path).read().strip())
    if not name:
        if sys.platform == "darwin":
            name = _quiet(lambda: subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True,
                                                 timeout=5).stdout.strip())
        name = name or socket.gethostname().split(".")[0]
        _quiet(lambda: (os.makedirs(os.path.dirname(path), exist_ok=True), open(path, "w").write(name + "\n")))
    return name


# ------------------------------------------------------------------------------------------------ while running
def write_info(run_dir: str) -> None:
    """run_info.json, once per run directory. Raises OSError if it cannot be written."""
    path = os.path.join(run_dir, "run_info.json")
    if os.path.exists(path):
        return
    commit = _quiet(lambda: _git(REPO, "rev-parse", "--short=10", "HEAD", timeout=5).strip())
    if commit and _quiet(lambda: _git(REPO, "--no-optional-locks", "status", "--porcelain", "-uno", timeout=5).strip()):
        commit += "+changes"
    info = {"host": computer(), "commit": commit, "started": time.time(), "command": " ".join(sys.argv),
            "operator": _quiet(lambda: _git(REPO, "config", "user.name", timeout=5).strip()) or _quiet(getpass.getuser)}
    with open(path, "w") as f:
        json.dump(info, f, indent=1)


def problem(run_dir: str, events, rawlog, raw_bytes_min: int = 1):
    """Why the logs are not good enough to turn torque on, or None."""
    if events is None or events.closed:
        return "the event log is not open"
    if rawlog is None or rawlog.f is None:
        return "the raw log is not open"
    if rawlog.failed:
        return f"the raw log failed to write ({rawlog.failed})"
    try:
        events.flush()
        os.fsync(events.fileno())
        for what, p in (("event", events.name), ("raw", rawlog.path), ("run info", os.path.join(run_dir, "run_info.json"))):
            if os.path.getsize(p) < raw_bytes_min:
                return f"the {what} log is empty"
        free = shutil.disk_usage(run_dir).free
    except OSError as e:
        return f"a log does not write ({e})"
    if free < MIN_FREE_BYTES:
        return f"only {free / 1e6:.0f} MB free on the disk (needs {MIN_FREE_BYTES / 1e6:.0f})"
    return None

