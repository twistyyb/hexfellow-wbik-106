"""Baselines for the whole-body wipe: the same wipe_lap with the base parked while the hand wipes.

drive-stop-wipe: the base parks at stations along the recommended base trajectory. The hand wipes the stretch
  of the lap around each station, then holds still while the base drives to the next one.
base-locked: the base parks once, in the middle of the first side, and the hand wipes one station's stretch.
"""
import inspect
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from ..trajectory import FunctionTrajectory
from .base_reference import BaseReferenceSettings, base_reference
from .path import smooth, wipe_lap

MODES = ("drive-stop-wipe", "base-locked")


@dataclass(frozen=True)
class BaselineSettings:
    station_m: float = 0.18        # edge wiped per station; longer stations drive the wrist into its limits
    station_ahead_m: float = 0.2   # parked base, ahead of the stretch center along the side
    drive_speed_m_s: float = 0.1   # mean speed between stations
    lock_cost: float = 1e4         # base reference cost holding the base still


def lap_parameters(document):
    defaults = {k: p.default for k, p in inspect.signature(wipe_lap).parameters.items()
                if p.default is not inspect.Parameter.empty}
    return {**defaults, **document.get("wipe_lap", {})}


def baseline_document(mode, document, table_path, settings=BaselineSettings()):
    """base-locked shortens the lap to one station's stretch in the middle of the first side."""
    if mode != "base-locked":
        return document
    width = yaml.safe_load(Path(table_path).read_text())["table"]["size_m"][1]
    lap = dict(document["wipe_lap"], sides=1, end_margin=(width - settings.station_m) / 2)
    return dict(document, name=f"{document.get('name', 'wipe')}_base_locked", wipe_lap=lap)


def baseline(mode, trajectory, start, keepout, lap, settings=BaselineSettings()):
    """trajectory: a FunctionTrajectory of wipe_lap. Returns (trajectory, reference(t), wiping(t)): wiping is
    True while the base is parked and the hand wipes."""
    lead_s, advance = lap["lead_in_s"], lap["stroke_spacing_m"] / lap["stroke_period_s"]
    duration = trajectory.duration
    parked = base_reference(trajectory.pose, start, keepout, BaseReferenceSettings(ahead_m=settings.station_ahead_m))
    if mode == "base-locked":
        edges = np.array([lead_s, duration])
    else:
        edges = np.r_[np.arange(lead_s, duration, settings.station_m / advance), duration]
        edges = np.r_[edges[:-1][np.diff(edges) > 1.], duration]
    stations = [(a, b, (a + b) / 2) for a, b in zip(edges[:-1], edges[1:])]

    def drive(m, n):
        times = np.linspace(m, n, 100)
        steps = np.diff([parked(x) for x in times], axis=0)
        length = np.r_[0., np.cumsum(np.linalg.norm(steps[:, :2], axis=1) +
                                     np.abs(steps[:, 2]) * settings.drive_speed_m_s / .3)]
        duration = max(2., length[-1] / settings.drive_speed_m_s)
        return duration, lambda tau: parked(np.interp(smooth(tau, duration) * length[-1], length, times))

    phases = [(lead_s, lambda tau: tau, parked, False)]
    previous = lead_s
    for a, b, middle in stations:
        d, base = drive(previous, middle)
        phases.append((d, lambda tau, a=a: a, base, False))
        phases.append((b - a, lambda tau, a=a: a + tau, lambda tau, m=middle: parked(m), True))
        previous = middle

    def at(t):
        for i, (length, lap_time, base, wiping) in enumerate(phases):
            if t <= length or i == len(phases) - 1:
                tau = min(t, length)
                return lap_time(tau), base(tau), wiping
            t -= length

    staged = FunctionTrajectory(lambda t: trajectory.pose(at(t)[0]), sum(p[0] for p in phases))
    return staged, lambda t: at(t)[1], lambda t: at(t)[2]
