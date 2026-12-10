"""Open and close the left UMI gripper at a running pick-wipe trajectory's gripper tags (scripts/make_pick_wipe.py).

  .venv/bin/python scripts/umi_pick.py                          # 003L, on the robot computer; then start the run
  .venv/bin/python scripts/umi_pick.py --sim --runs <folder>    # software board, against any run folder

Start it before scripts/robot_run.sh. It turns torque on, zeroes the load cells and opens the fingers, then waits for
the next run folder under --runs, reads the gripper tags from that run's copy of the trajectory and follows
diagnostic.trajectory.time_s in its control.jsonl, as scripts/run_panel.py does. Targets are streamed every driver
loop period (the driver faults after 0.1 s without one). A close is force feedback (force_close.py): fast to
--approach-deg, then creeping in until the pads feel the object, then holding --hold-n. Grip mode limits the squeeze to --force-max-n and faults
after --grip-max-s of contact, which must cover the trajectory's hold (pick.contact_s) with 15 s to spare.
It logs whether the pads felt the object after each close (else 'missed' at --close-to-deg) and whether contact ended before the
open ('dropped'). When the run ends, faults or its log stops, the gripper keeps its last target and asks before
opening. Every gripper fault releases: the object drops. Nothing here moves the arm.
Output: runs/umi_gripper/pick_<time>/ (events.jsonl and the driver's logs).
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_pick_wipe import GRIP_SPARE_S, gripper_events  # noqa: E402
from hexfellow_deploy.umi_gripper import config, driver, facts, loadcells, port, sim_board  # noqa: E402
from hexfellow_deploy.umi_gripper.force_close import ForceClose  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIM_CAP_JAW_DEG = 13.3     # the grey tube (12.6-14 deg on the robot)
DROP_S = 0.3        # contact lost this long while closed is a drop
STALE_S = 1.0       # no new control rows this long: the run has stopped


class RunLog:
    """Newest trajectory time and end state of a run, from its control.jsonl and control_final.json."""

    def __init__(self, folder, name=None):
        self.folder, self.offset, self.name = Path(folder), 0, name     # name: only that plan's rows (plan_2 restarts time)
        self.time_s, self.finished, self.fault, self.row_at = None, False, None, None

    def poll(self):
        final = self.folder / 'control_final.json'
        if final.exists():
            try:
                data = json.loads(final.read_text())
                self.fault, self.finished = data.get('fault'), True
            except ValueError:
                pass
        path = self.folder / 'control.jsonl'
        if not path.exists():
            return
        with path.open('rb') as stream:
            stream.seek(self.offset)
            data = stream.read()
        end = data.rfind(b'\n')
        if end < 0:
            return
        self.offset += end + 1
        self.row_at = time.monotonic()
        for line in data[:end].split(b'\n'):
            try:
                progress = json.loads(line).get('diagnostic', {}).get('trajectory') or {}
            except ValueError:
                continue
            if self.name and progress.get('name') not in (None, self.name):
                continue
            if progress.get('time_s') is not None:
                self.time_s = progress['time_s']
            self.finished = self.finished or bool(progress.get('finished'))

    def stopped(self):
        return self.finished or (self.row_at is not None and time.monotonic() - self.row_at > STALE_S)


def next_run(runs, since):
    while True:
        folders = [p.parent for p in Path(runs).glob('*/invocation.json') if p.stat().st_mtime >= since]
        if folders:
            return max(folders, key=lambda p: (p / 'invocation.json').stat().st_mtime)
        time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gripper", default="003L", help="003L (the robot's left hand) or 003R")
    ap.add_argument("--sim", action="store_true", help="the driver's software board instead of the real gripper")
    ap.add_argument("--runs", default=str(ROOT / "runs"), help="where scripts/robot_run.sh writes run folders")
    ap.add_argument("--open-deg", type=float, default=30.0)
    ap.add_argument("--approach-deg", type=float, default=20.0, help="close at speed to here, then creep (a few deg over the object)")
    ap.add_argument("--close-to-deg", type=float, default=5.0, help="the creep stops here: no contact by then is a miss")
    ap.add_argument("--creep-dps", type=float, default=5.0)
    ap.add_argument("--hold-n", type=float, default=2.5, help="tip force the close holds")
    ap.add_argument("--force-max-n", type=float, default=3.0, help="grip mode's force cap, the backstop over --hold-n")
    ap.add_argument("--grip-max-s", type=float, default=120.0)
    ap.add_argument("--speed-cap-pct", type=float, default=9.0, help="finger speed cap (9 = 30 deg/s, the driver default); lower closes more gently on a rigid object")
    a = ap.parse_args()

    f = facts.by_name(a.gripper)
    state = ROOT / "runs" / "umi_gripper" / ("sim_state" if a.sim else "state")
    out = ROOT / "runs" / "umi_gripper" / f"pick_{datetime.now():%Y%m%d_%H%M%S}"
    cfg = config.DriverConfig.load(None, state_dir=str(state), grip=True, grip_force_max_n=a.force_max_n,
                                   grip_max_s=a.grip_max_s, contact_check_at_startup=not a.sim,
                                   speed_cap_pct=a.speed_cap_pct, grip_squeeze=False)
    board = None
    if a.sim:
        board = sim_board.SimBoard(sim_board.SimWorld(), f, start_opening=15.0)
        transport = lambda: sim_board.SimTransport(board)  # noqa: E731
    else:
        path = port.find_port(f.uid)
        transport = lambda: port.TtyTransport(path)  # noqa: E731
    g = driver.Gripper(f, cfg, transport, str(out), allow_torque=True)
    cells = loadcells.LoadCells(f.uid, str(state)).attach(g)
    g.grip.force = cells.grip_force
    log_file = None

    def log(kind, **kw):
        row = dict(kind=kind, wall=round(time.time(), 3), **kw)
        print(f"{f.name}: {kind} " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)
        if log_file:
            log_file.write(json.dumps(row) + "\n")
            log_file.flush()

    def ask(prompt):
        if not a.sim:
            input(prompt)

    def jaw_deg():
        measured = g.measured_jaw()
        return None if measured is None else round(measured[0], 2)

    def stream(opening, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end and g.state != driver.FAULT:
            g.set_target(opening, 0.0)
            time.sleep(cfg.loop_period_s)
        g.hold()

    try:
        ask(f"{f.name}: jaws empty and the E-stop in reach? Enter to turn torque on, Ctrl-C to stop. ")
        g.startup(jaws_empty=True)
        g.hold()
        time.sleep(2.0)
        for _ in range(2):
            cells.zero_by_hand()
            while cells.zero.mode:
                time.sleep(0.05)
            if cells.calibrated:
                break
        print(f"{f.name}: {cells.zero.message}", flush=True)
        if not cells.calibrated:
            raise SystemExit(f"{f.name}: no load-cell zero, so grip mode can't feel the object")
        stream(a.open_deg, 1.5)
        out.mkdir(parents=True, exist_ok=True)
        log_file = (out / "events.jsonl").open("a")
        since = time.time()
        print(f"{f.name}: open and holding; waiting for a new run under {a.runs} (start scripts/robot_run.sh now)",
              flush=True)
        folder = next_run(a.runs, since)
        invocation = json.loads((folder / "invocation.json").read_text())
        trajectory = Path(invocation["workspace"]) / invocation["trajectory"]
        if not trajectory.exists():
            print(f"{f.name}: waiting for {trajectory.name} (a sensed run plans after the lift)", flush=True)
        while not trajectory.exists() or (folder / "multi_phase").exists() and trajectory.name == "plan.yaml":
            if trajectory.exists():     # scripts/trace_line.sh: the first plan only drives up, the pick is in plan_2
                trajectory = trajectory.with_name("plan_2.yaml")
                print(f"{f.name}: two plans; waiting for {trajectory.name}", flush=True)
            if (folder / "abort").exists() or (folder / "control_final.json").exists():
                raise SystemExit(f"{f.name}: the run ended before its plan; gripper still open")
            time.sleep(0.2)
        document = yaml.load(trajectory.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))  # a trace plan is ~0.6 MB: the pure-Python parser faulted the driver (slow_cycle)
        events = gripper_events(document)
        hold_s = (document.get("pick") or {}).get("contact_s")
        log("run", folder=folder.name, trajectory=document.get("name"), events=events, contact_s=hold_s)
        if not events or hold_s is None or hold_s > a.grip_max_s - GRIP_SPARE_S:
            log("refused", why=f"no pick tags, or the hold {hold_s} s is over --grip-max-s {a.grip_max_s:g} - "
                f"{GRIP_SPARE_S:g}: the gripper stays open")
            events = []
        run = RunLog(folder, document.get("name"))
        closer, closed_at, felt, lost_at, index, last_print = None, None, False, None, 0, 0.0
        while g.state != driver.FAULT:
            run.poll()
            now = time.monotonic()
            while index < len(events) and run.time_s is not None and run.time_s >= events[index][0]:
                at, kind = events[index]
                index += 1
                log(kind, planned_s=at, trajectory_s=round(run.time_s, 3), late_s=round(run.time_s - at, 3))
                if kind == "close":
                    closer = ForceClose(g, a.approach_deg, a.close_to_deg, a.hold_n, a.creep_dps)
                    closed_at, felt, lost_at = now, False, None
                    if board is not None:
                        board.switches["object"] = {"jaw": SIM_CAP_JAW_DEG, "n_per_deg": 6.0, "extra_n": 0.3}
                else:
                    closer, closed_at = None, None
                    if board is not None:
                        board.switches["object"] = None
            g.set_target(closer.step(now) if closer else a.open_deg, 0.0)
            if closed_at is not None:
                if g.grip.contact:
                    if not felt:
                        log("gripped", after_s=round(now - closed_at, 2), jaw_deg=jaw_deg(), force_n=g.grip.status()["force_n"])
                    felt, lost_at = True, None
                elif felt:
                    lost_at = lost_at or now
                    if now - lost_at > DROP_S:
                        log("dropped", trajectory_s=run.time_s)
                        felt = False
                elif closer.missed:
                    log("missed", trajectory_s=run.time_s, jaw_deg=jaw_deg())
                    closed_at = None
            if now - last_print > 5.0:
                s = g.grip.status()
                print(f"[t {run.time_s if run.time_s is None else round(run.time_s, 1)} s] {g.state} contact={s['contact']} "
                      f"force={s['force_n']} N peak={s['peak_n']} N", flush=True)
                last_print = now
            if run.stopped():
                break
            time.sleep(cfg.loop_period_s)
        if g.state == driver.FAULT:
            log("fault", info=g.fault_info, trajectory_s=run.time_s)
        else:
            g.hold()
            log("run_ended", trajectory_s=run.time_s, finished=run.finished, run_fault=run.fault,
                contact=g.grip.contact)
            if g.grip.contact:
                left = a.grip_max_s - (time.monotonic() - g.grip.since)
                print(f"{f.name}: STILL HOLDING the object; grip mode drops it in {left:.0f} s.", flush=True)
                ask("Hold the object or clear the table under it, then Enter to open. ")
                stream(a.open_deg, 1.5)
                log("opened_by_operator")
            ask(f"{f.name}: Enter to turn torque off (the fingers go limp). ")
    except KeyboardInterrupt:
        pass
    finally:
        print(f"{f.name}: fault: {g.fault_info}" if g.fault_info else f"{f.name}: stopping, torque off", flush=True)
        g.close()
        if board is not None:
            board.close()
        if log_file:
            log_file.close()
    print(f"logs: {out}")
    return 1 if g.fault_info else 0


if __name__ == "__main__":
    raise SystemExit(main())
