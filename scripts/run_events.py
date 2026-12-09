"""Append timestamped events to runs/<run>/events.jsonl, so a run can be cut into phases later.

    from run_events import log_event
    log_event(run, 'sensing_done', fit_residual_m=0.024)

One JSON object per line: wall_s (unix time), mono_s (time.monotonic(), the clock control.jsonl's started_s uses on
the same machine), event, and the extra fields.
"""
import json
import time
from pathlib import Path


def log_event(run, event, **fields):
    row = dict(wall_s=round(time.time(), 3), mono_s=round(time.monotonic(), 3), event=event, **fields)
    with (Path(run) / 'events.jsonl').open('a') as file:
        file.write(json.dumps(row) + '\n')
