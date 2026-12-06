import importlib.util
import json
import time
from pathlib import Path

from hexfellow_deploy.umi_gripper import config, driver, facts, loadcells, pair, sim_board


def test_pair_grips_an_object_on_the_software_board_and_releases(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    (state / "mount.json").write_text(json.dumps({"recorded_by": "test", "date": "2026-12-05", "grippers": {
        u: {"hand": "left" if f.name == "003L" else "right", "shear_sign": 1} for u, f in facts.GRIPPERS.items()}}))
    cfg = config.DriverConfig.load(None, state_dir=str(state), grip=True, grip_force_max_n=4.0,
                                   contact_check_at_startup=False)
    world = sim_board.SimWorld()
    boards, grips, cells = [], [], []
    for f in facts.GRIPPERS.values():
        b = sim_board.SimBoard(world, f, start_opening=15.0)
        g = driver.Gripper(f, cfg, (lambda b=b: sim_board.SimTransport(b)), str(tmp_path / "run"), allow_torque=True)
        lc = loadcells.LoadCells(f.uid, str(state)).attach(g)
        g.grip.force = lc.grip_force
        boards.append(b), grips.append(g), cells.append(lc)
    p = pair.GripperPair(grips, config.require_mount(str(state), [g.uid for g in grips]))
    try:
        p.startup(jaws_empty=True)
        p.hold()
        time.sleep(1.0)
        for _ in range(3):
            for lc in cells:
                if not lc.calibrated:
                    lc.zero_by_hand()
            while any(lc.zero.mode for lc in cells):
                time.sleep(0.05)
        assert all(lc.calibrated for lc in cells)
        boards[1].switches["object"] = {"jaw": 15.0, "n_per_deg": 1.5, "extra_n": 0.3}
        end = time.monotonic() + 3.0
        while time.monotonic() < end:
            p.set_target([[20.0, 0.0], [5.0, 0.0]])
            time.sleep(0.02)
        assert p.fault() is None
        right = p.hands()[1]
        assert right.grip.contact and right.grip.f > 1.0 and right.grip.peak_n < cfg.grip_force_fault_n
    finally:
        p.close()
        for b in boards:
            b.close()
    assert all(g.release_result for g in grips)


def test_watch_sends_nothing_and_follows_a_hand_moved_finger():
    spec = importlib.util.spec_from_file_location("umi_watch", Path(__file__).parents[1] / "scripts/umi_watch.py")
    umi_watch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(umi_watch)
    f = facts.by_name("003L")
    board = sim_board.SimBoard(sim_board.SimWorld(), f, start_opening=15.0, noise_steps=0, invalid_p=0.0)
    heard = []
    serve = board.servo_packet
    board.servo_packet = lambda pkt: heard.append(pkt) or serve(pkt)
    before = {sid: (s.torque, s.goal) for sid, s in board.servos.items()}
    w = umi_watch.Watch(f, sim_board.SimTransport(board))
    try:
        time.sleep(0.3)
        L0, R0 = w.fingers()
        w.line()
        with board.lock:
            board.servos[1].pos -= 10.0 / (360 / 4096)
        time.sleep(0.1)
        L1, R1 = w.fingers()
        assert abs(L1 - L0 - 10.0) < 0.2 and abs(R1 - R0) < 0.2
        assert "( +10.0)" in w.line()
    finally:
        w.close()
        board.close()
    assert w.port.lost is None and w.port.stats["requests"] == 0
    assert heard == [] and {sid: (s.torque, s.goal) for sid, s in board.servos.items()} == before
