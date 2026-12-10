"""Hold the wiping eraser with one UMI gripper, in grip mode, until Ctrl-C, a fault or --hold-s.

  .venv/bin/python scripts/umi_hold.py --sim                        # software board, no hardware
  .venv/bin/python scripts/umi_hold.py --gripper 003R               # the real gripper, on the robot computer

Runs beside the arm runtime as its own process; nothing here moves the arm. Grip mode faults after
--grip-max-s of contact (60 s, at most 120), so --regrip-every-s opens to 3 deg past where the jaws met, for
--regrip-open-s, and closes again. Each close is force feedback (force_close.py): fast to --approach-deg,
then creeping in until the pads feel the eraser, then holding --hold-n. Every fault releases both servos: the eraser drops. On exit torque goes off
and the fingers go limp, so hold the eraser before stopping. The driver has no watchdog: if this process dies
with torque on, the servos keep squeezing until the E-stop cuts their 12 V.
Output: runs/umi_gripper/hold_<time>/ (the driver's event and raw logs).
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

from hexfellow_deploy.umi_gripper import config, driver, facts, loadcells, port, sim_board
from hexfellow_deploy.umi_gripper.force_close import ForceClose

ROOT = Path(__file__).resolve().parents[1]
SIM_ERASER_JAW_DEG = 15.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gripper", default="003R", help="003L or 003R")
    ap.add_argument("--sim", action="store_true", help="the driver's software board instead of the real gripper")
    ap.add_argument("--approach-deg", type=float, default=20.0, help="close at speed to here, then creep (a few deg over the object)")
    ap.add_argument("--close-to-deg", type=float, default=5.0, help="the creep stops here: no contact by then is a miss")
    ap.add_argument("--creep-dps", type=float, default=5.0)
    ap.add_argument("--hold-n", type=float, default=3.0, help="tip force the close holds")
    ap.add_argument("--force-max-n", type=float, default=4.0, help="grip mode's force cap, the backstop over --hold-n")
    ap.add_argument("--grip-max-s", type=float, default=60.0)
    ap.add_argument("--speed-cap-pct", type=float, default=9.0, help="finger speed cap (9 = 30 deg/s, the driver default); lower closes more gently on a rigid object")
    ap.add_argument("--regrip-every-s", type=float, default=0.0, help="0: never")
    ap.add_argument("--regrip-open-s", type=float, default=0.5)
    ap.add_argument("--hold-s", type=float, default=float("inf"))
    a = ap.parse_args()

    f = facts.by_name(a.gripper)
    state = ROOT / "runs" / "umi_gripper" / ("sim_state" if a.sim else "state")
    run_dir = ROOT / "runs" / "umi_gripper" / f"hold_{datetime.now():%Y%m%d_%H%M%S}"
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
    g = driver.Gripper(f, cfg, transport, str(run_dir), allow_torque=True)
    cells = loadcells.LoadCells(f.uid, str(state)).attach(g)
    g.grip.force = cells.grip_force

    def ask(prompt):
        if not a.sim:
            input(prompt)

    def stream(opening, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end and g.state != driver.FAULT:
            g.set_target(opening, 0.0)
            time.sleep(cfg.loop_period_s)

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
            raise SystemExit(f"{f.name}: no load-cell zero, so grip mode can't see the eraser")
        ask("Put the eraser between the open fingers and hold it there. Enter to close. ")
        if board is not None:
            board.switches["object"] = {"jaw": SIM_ERASER_JAW_DEG, "n_per_deg": 1.5, "extra_n": 0.3}
        start = last_regrip = last_print = time.monotonic()
        contact_jaw, closer = None, ForceClose(g, a.approach_deg, a.close_to_deg, a.hold_n, a.creep_dps)
        while time.monotonic() - start < a.hold_s and g.state != driver.FAULT:
            now = time.monotonic()
            if g.grip.contact and contact_jaw is None:
                contact_jaw = g.measured_jaw()[0]
                print(f"{f.name}: eraser gripped, jaw {contact_jaw:.1f} deg", flush=True)
            if a.regrip_every_s and contact_jaw is not None and now - last_regrip > a.regrip_every_s:
                print(f"{f.name}: re-grip", flush=True)
                stream(contact_jaw + 3.0, a.regrip_open_s)
                closer = ForceClose(g, contact_jaw + 1.5, a.close_to_deg, a.hold_n, a.creep_dps)
                last_regrip = time.monotonic()
            if closer.missed:
                print(f"{f.name}: missed, nothing felt down to {a.close_to_deg:g} deg", flush=True)
                break
            g.set_target(closer.step(now), 0.0)
            time.sleep(cfg.loop_period_s)
            if now - last_print > 5.0:
                s = g.grip.status()
                print(f"[{now - start:6.1f} s] {g.state} contact={s['contact']} force={s['force_n']} N "
                      f"peak={s['peak_n']} N contacts={s['contacts']}", flush=True)
                last_print = now
    except KeyboardInterrupt:
        pass
    finally:
        print(f"{f.name}: fault: {g.fault_info}" if g.fault_info else f"{f.name}: stopping, torque off", flush=True)
        g.close()
        if board is not None:
            board.close()
    print(f"logs: {run_dir}")
    return 1 if g.fault_info else 0


if __name__ == "__main__":
    raise SystemExit(main())
