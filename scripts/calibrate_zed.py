"""Intrinsics of the ZED head camera's raw left image over USB (no ZED SDK), from a printed ChArUco board.

    .venv/bin/python scripts/calibrate_zed.py board runs/zed_calib/board.pdf
    .venv/bin/python scripts/calibrate_zed.py capture runs/zed_calib/images
    .venv/bin/python scripts/calibrate_zed.py calibrate runs/zed_calib/images --square-mm 33.5

`board` writes a Letter landscape page to print at 100 % (no fit to page). Measure one square with a ruler and
pass it to `calibrate`. `capture` saves a frame each time the board is seen in a new place or size; move it over
the whole image, near and far, tilted up to about 45 degrees. While it runs, http://localhost:8090 shows the camera
with the detected board (on another computer: ssh -L 8090:localhost:8090 <desktop>). `calibrate` writes
calibration/config/camera/zed_raw_left_intrinsics_<date>.json.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from hexfellow_deploy.robotics.calibration.charuco import make_board
from tool_log import tool_session

BOARD_FILE = Path(__file__).resolve().parents[1] / "calibration/config/camera/charuco_letter_35mm.json"
DPI = 300
MODES = {"2k": (2208, 1242), "1080": (1920, 1080), "720": (1280, 720), "vga": (672, 376)}


def board_config(square_mm=None):
    config = json.loads(BOARD_FILE.read_text())
    if square_mm:
        scale = square_mm / 1000 / config["square_length_m"]
        config["square_length_m"] *= scale
        config["marker_length_m"] *= scale
    return config


def write_board(out):
    config = board_config()
    square_px = round(config["square_length_m"] * 1000 / 25.4 * DPI)
    size = (config["squares_x"] * square_px, config["squares_y"] * square_px)
    pattern = make_board(config).generateImage(size, marginSize=0, borderBits=config["marker_border_bits"])
    page = np.full((round(8.5 * DPI), round(11 * DPI)), 255, np.uint8)
    y, x = (page.shape[0] - size[1]) // 2, (page.shape[1] - size[0]) // 2
    page[y:y + size[1], x:x + size[0]] = pattern
    mm = DPI / 25.4
    bar_y = y + size[1] + round(8 * mm)
    cv2.line(page, (x, bar_y), (x + round(50 * mm), bar_y), 0, 4)
    note = (f"Print at 100% / actual size. The bar is 50 mm; each square "
            f"{square_px / DPI * 25.4:.1f} mm. Measure one and pass --square-mm.")
    cv2.putText(page, note, (x + round(55 * mm), bar_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(page).save(out, dpi=(DPI, DPI), resolution=DPI)
    print(f"{out}: print on Letter at 100 %; each square should measure {square_px / DPI * 25.4:.1f} mm")


def detector(config):
    return cv2.aruco.CharucoDetector(make_board(config))


def zed_device():
    for node in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda n: int(n.name[5:])):
        if "ZED" in (node / "name").read_text():
            return f"/dev/{node.name}"
    return "/dev/video0"


class ZedLeft:
    """The ZED's left image over USB at one of MODES. A failed read reopens the camera and retries for
    retry_s, since the ZED's USB link sometimes fails to start streaming or drops for a moment."""
    def __init__(self, device=None, mode="1080", retry_s=10.):
        self.requested, (self.width, self.height) = device, MODES[mode]
        self.retry_s = retry_s
        self.open()

    def open(self):
        """device None: the ZED, found by name each time, since it can come back under another number."""
        self.device = self.requested or zed_device()
        self.cap = cv2.VideoCapture(self.device)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2 * self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def read(self):
        ok, frame = self.cap.read()
        give_up = time.monotonic() + self.retry_s
        while not ok:
            if time.monotonic() > give_up:
                raise RuntimeError(f"no frame from {self.device} for {self.retry_s:.0f} s")
            print(f"no frame from {self.device}; reopening it", flush=True)
            self.cap.release()
            time.sleep(.5)
            self.open()
            ok, frame = self.cap.read()
        image = frame[:, :frame.shape[1] // 2]
        if image.shape[:2] != (self.height, self.width):
            raise RuntimeError(f"camera gave {image.shape[1]}x{image.shape[0]}, not {self.width}x{self.height}")
        return image


class LiveView:
    """The newest annotated frame as an MJPEG stream on localhost."""
    def __init__(self, port):
        self.jpeg, self.lock = None, threading.Lock()
        view = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with view.lock:
                            jpeg = view.jpeg
                        if jpeg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()

    def publish(self, small, text):
        """`small`: an already drawn image about 960 px wide; `text` goes on top."""
        cv2.putText(small, text, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
        cv2.putText(small, text, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        with self.lock:
            self.jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()


def shrink(image, width=960):
    return cv2.resize(image, (width, round(width * image.shape[0] / image.shape[1]))), width / image.shape[1]


def capture(out, device, mode, count, min_corners, port):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    zed = ZedLeft(device, mode)
    width, height = zed.width, zed.height
    find = detector(board_config())
    live = LiveView(port)
    start = len(list(out.glob("view_*.png")))
    saved, last = [], 0.0
    print(f"capturing {count} views at {width}x{height} (left eye); live view on http://localhost:{port}; "
          "Ctrl-C to stop early", flush=True)
    while len(saved) < count:
        image = zed.read()
        corners, ids, _, _ = find.detectBoard(image)
        n = 0 if ids is None else len(ids)
        small, scale = shrink(image)
        for x, y, _ in saved:
            cv2.circle(small, (round(x * small.shape[1]), round(y * small.shape[0])), 8, (255, 160, 0), -1)
        if ids is not None:
            cv2.aruco.drawDetectedCornersCharuco(small, corners * scale, ids, (0, 255, 0))
        live.publish(small, f"saved {len(saved)}/{count}   corners {n}")
        if n < min_corners or time.monotonic() - last < 1.0:
            continue
        points = corners.reshape(-1, 2) / (width, height)
        view = np.r_[points.mean(axis=0), np.log(np.ptp(points, axis=0).prod() + 1e-6) / 4]
        if saved and min(np.linalg.norm(view - v) for v in saved) < 0.08:
            continue
        saved.append(view)
        last = time.monotonic()
        name = out / f"view_{start + len(saved):02d}.png"
        cv2.imwrite(str(name), image)
        x, y = view[:2]
        print(f"saved {name.name}: {n} corners, board centre at {x:.2f}, {y:.2f} of the image", flush=True)
    zed.cap.release()


def calibrate(folder, square_mm, out):
    config = board_config(square_mm)
    board, find = make_board(config), detector(config)
    objects, images, names, size = [], [], [], None
    for path in sorted(Path(folder).glob("view_*.png")):
        image = cv2.imread(str(path))
        size = image.shape[1::-1]
        corners, ids, _, _ = find.detectBoard(image)
        if ids is None or len(ids) < 8:
            continue
        obj, img = board.matchImagePoints(corners, ids)
        objects.append(obj)
        images.append(img)
        names.append(path.name)
    if len(objects) < 10:
        raise SystemExit(f"only {len(objects)} usable views in {folder}; capture more")
    flags = cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST
    k0 = np.array([[1000., 0, size[0] / 2], [0, 1000., size[1] / 2], [0, 0, 1]])
    keep = list(range(len(names)))
    while True:
        rms, k, dist, rvecs, tvecs, sd, _, per_view = cv2.calibrateCameraExtended(
            [objects[i] for i in keep], [images[i] for i in keep], size, k0.copy(), None, flags=flags)
        errors = dict(zip((names[i] for i in keep), per_view.ravel().tolist()))
        bad = [i for i in keep if errors[names[i]] > 3 * np.median(list(errors.values()))]
        if not bad:
            break
        print("dropped (over 3x the median view error):", ", ".join(f"{names[i]} {errors[names[i]]:.2f} px" for i in bad))
        keep = [i for i in keep if i not in bad]
    sd = sd.ravel()
    points = np.concatenate([images[i].reshape(-1, 2) for i in keep])
    lo, hi = points.min(axis=0) / size, points.max(axis=0) / size
    result = {
        "camera": "ZED 2i head camera, raw LEFT image over USB (UVC), not SDK-rectified",
        "width": size[0], "height": size[1], "K": k.tolist(),
        "distortion": dist.ravel().tolist(), "distortion_model": "opencv k1 k2 p1 p2 k3, p1 = p2 = 0, fx = fy",
        "std_px": {"f": sd[1], "cx": sd[2], "cy": sd[3]}, "rms_px": rms, "views": errors,
        "corner_coverage": {"x": [lo[0], hi[0]], "y": [lo[1], hi[1]]},
        "board": config, "square_mm_measured": square_mm, "date": time.strftime("%Y-%m-%d"),
    }
    out = Path(out or BOARD_FILE.parent / f"zed_raw_left_intrinsics_{time.strftime('%Y%m%d')}.json")
    out.write_text(json.dumps(result, indent=1))
    print(f"{len(keep)} views, RMS {rms:.3f} px")
    print(f"f {k[0, 0]:.1f} ± {sd[1]:.1f}, cx {k[0, 2]:.1f} ± {sd[2]:.1f}, cy {k[1, 2]:.1f} ± {sd[3]:.1f} px")
    print("distortion =", np.round(dist.ravel(), 4).tolist())
    print(f"corners cover x {lo[0]:.2f}-{hi[0]:.2f}, y {lo[1]:.2f}-{hi[1]:.2f} of the image")
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("board").add_argument("out")
    p = sub.add_parser("capture")
    p.add_argument("out")
    p.add_argument("--device", help="default: the ZED, found by name")
    p.add_argument("--mode", choices=MODES, default="1080")
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--min-corners", type=int, default=12)
    p.add_argument("--port", type=int, default=8090)
    p = sub.add_parser("calibrate")
    p.add_argument("folder")
    p.add_argument("--square-mm", type=float, required=True)
    p.add_argument("--out")
    a = parser.parse_args()
    if a.command == "board":
        write_board(a.out)
    elif a.command == "capture":
        capture(a.out, a.device, a.mode, a.count, a.min_corners, a.port)
    else:
        calibrate(a.folder, a.square_mm, a.out)


if __name__ == "__main__":
    with tool_session("calibrate_zed"):
        main()
