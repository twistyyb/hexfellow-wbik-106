"""Print both UMI grippers' finger encoder angles live, to find which board is on which arm. Writes nothing.

  .venv/bin/python scripts/umi_watch.py --sim                   # software boards, no hardware
  .venv/bin/python scripts/umi_watch.py                         # 003L and 003R, on the robot computer
  .venv/bin/python scripts/umi_watch.py --gripper 003L

Move one finger by hand: its board's L or R angle and its change since start (in brackets) follow it.
Only the board's own sensor stream is read (S records from the encoders, T frames for the UID). No servo request,
board command or any other byte is sent: the transport's write raises, so a write attempt shows as PORT LOST.
Torque is never touched, so a finger that has torque on stays on; cut 12 V if that was not wanted.
Runs as its own process; a gripper another process holds can't be opened (exclusive tty).
"""
import argparse
import time

from hexfellow_deploy.umi_gripper import facts, port, sim_board
from hexfellow_deploy.umi_gripper.angles import finger_l, finger_r, jaw


def refuse_write(data):
    raise PermissionError("umi_watch is read-only")


class Watch:
    def __init__(self, f, transport):
        self.f, self.s, self.uid, self.start = f, None, None, None
        transport.write = refuse_write
        self.port = port.Port(transport, f.uid, {}, read_only=True, on_s=self._on_s, on_t=self._on_t)

    def _on_s(self, r, recv_ns):
        self.s = r

    def _on_t(self, t, recv_ns):
        self.uid = t.uid

    def fingers(self):
        r = self.s
        if r is None or r.enc_l is None or r.enc_r is None:
            return None
        return finger_l(r.enc_l), finger_r(r.enc_r)

    def line(self):
        name = self.f.name if self.uid in (None, self.f.uid) else f"{self.f.name}(UID {self.uid}!)"
        if self.port.lost:
            return f"{name} PORT LOST: {self.port.lost}"
        lr = self.fingers()
        if lr is None:
            return f"{name} no valid encoder record"
        self.start = self.start or lr
        L, R = lr
        opening, shear = jaw(L, R)
        return (f"{name} L {L:+6.1f} ({L - self.start[0]:+6.1f})  R {R:+6.1f} ({R - self.start[1]:+6.1f})  "
                f"jaw {opening:+6.1f} shear {shear:+5.1f}")

    def close(self):
        self.port.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gripper", action="append", help="003L or 003R; repeat for both (default: both)")
    ap.add_argument("--sim", action="store_true", help="the driver's software boards instead of the real grippers")
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--seconds", type=float, default=float("inf"))
    a = ap.parse_args()

    grippers = [facts.by_name(n) for n in a.gripper or ("003L", "003R")]
    world = sim_board.SimWorld()
    boards, watches = [], []
    try:
        for f in grippers:
            if a.sim:
                boards.append(sim_board.SimBoard(world, f, start_opening=15.0))
                transport = sim_board.SimTransport(boards[-1])
            else:
                transport = port.TtyTransport(port.find_port(f.uid))
            watches.append(Watch(f, transport))
        time.sleep(0.3)
        end = time.monotonic() + a.seconds
        while time.monotonic() < end:
            print("   |   ".join(w.line() for w in watches), flush=True)
            time.sleep(1.0 / a.hz)
    except KeyboardInterrupt:
        pass
    finally:
        for w in watches:
            w.close()
        for b in boards:
            b.close()


if __name__ == "__main__":
    main()
