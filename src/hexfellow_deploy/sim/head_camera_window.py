"""A separate window showing the simulated head camera (``policy_rgb``) live.

The interactive viewer owns the main thread under ``mjpython``, and the project
ships ``opencv-python-headless`` (no ``cv2.imshow``), so the camera view runs in
its own Python process with its own GLFW window. The parent sends the plant's
``qpos`` over stdin; this process renders the calibrated head camera exactly as
``sim.scene.render_policy_rgb`` does (principal-point frustum, raw-margin crop,
focal-length remap), optionally runs the ArUco detector on the image, and draws
the result.

The image is what the camera would see; the detections are computed from the
image only. Display and perception prototyping only: nothing here feeds control.

    parent = HeadCameraWindow(plant.scene, table='configs/scenes/wipe_table.yaml')
    parent.send(plant.data.qpos)   # whenever a new frame is wanted
    parent.close()
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

WINDOW_TITLE = 'Head camera (policy_rgb, simulated)'


# --------------------------------------------------------------------------- parent side
class HeadCameraWindow:
    """Starts the camera window process and streams joint state to it."""

    def __init__(self, scene, table=None, scale=2.0, detect=True):
        k = np.asarray(scene.camera_k, dtype=float)
        config = dict(plant_xml=str(scene.xml_path), nq=int(scene.model.nq), k=k.tolist(),
                      size_wh=list(scene.camera_size_wh), raw_size_wh=list(scene.camera_raw_size_wh),
                      table=str(table) if table and detect else None, scale=float(scale))
        python = Path(sys.prefix) / 'bin' / 'python'   # plain interpreter, never mjpython
        python = str(python) if python.exists() else sys.executable
        src = str(Path(__file__).resolve().parents[2])
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [src, os.environ.get('PYTHONPATH')])))
        self.nq = config['nq']
        self.process = subprocess.Popen([python, '-m', 'hexfellow_deploy.sim.head_camera_window', json.dumps(config)],
                                        stdin=subprocess.PIPE, env=env)

    @property
    def open(self):
        return self.process.poll() is None

    def send(self, qpos):
        if not self.open:
            return False
        try:
            self.process.stdin.write(np.asarray(qpos, dtype='<f8').tobytes())
            self.process.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            return False

    def close(self):
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.terminate()


# --------------------------------------------------------------------------- rendering
class PolicyCameraRenderer:
    """Renders ``policy_rgb`` into the current GL context's offscreen buffer.

    Mirrors ``sim.scene.update_policy_camera`` / ``render_policy_rgb`` so the
    picture matches the calibrated policy image pixel for pixel."""

    def __init__(self, model, k, size_wh, raw_size_wh):
        import mujoco
        self.mujoco = mujoco
        self.model, self.data = model, mujoco.MjData(model)
        self.k = np.asarray(k, dtype=float)
        self.width, self.height = size_wh
        self.raw_width, self.raw_height = raw_size_wh
        model.vis.quality.offsamples = 0   # same as sim.scene.policy_renderer
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.scene = mujoco.MjvScene(model, maxgeom=10000)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.camera.fixedcamid = model.camera('policy_rgb').id
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0     # collision hulls are not image content
        self.option.sitegroup[:] = 0
        self.viewport = mujoco.MjrRect(0, 0, self.raw_width, self.raw_height)
        self.raw = np.empty((self.raw_height, self.raw_width, 3), dtype=np.uint8)
        crop_x, crop_y = (self.raw_width - self.width) // 2, (self.raw_height - self.height) // 2
        x = (np.arange(self.width, dtype=np.float32) - self.k[0, 2]) * self.k[1, 1] / self.k[0, 0] + self.k[0, 2] + crop_x
        y = np.arange(self.height, dtype=np.float32) + crop_y
        self.maps = np.meshgrid(x, y)
        self.cx, self.cy = self.k[0, 2] + crop_x, self.k[1, 2] + crop_y

    def render(self, qpos):
        import cv2
        mujoco = self.mujoco
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        mujoco.mjv_updateScene(self.model, self.data, self.option, None, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        for camera in self.scene.camera:   # calibrated principal point, as in update_policy_camera
            unit = camera.frustum_near / self.k[1, 1]
            camera.frustum_top = (self.cy + .5) * unit
            camera.frustum_bottom = -(self.raw_height - self.cy - .5) * unit
            camera.frustum_center = ((self.raw_width - 1) / 2 - self.cx) * unit
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        mujoco.mjr_render(self.viewport, self.scene, self.context)
        mujoco.mjr_readPixels(self.raw, None, self.viewport, self.context)
        return cv2.remap(np.flipud(self.raw), *self.maps, interpolation=cv2.INTER_LINEAR)


class MarkerOverlay:
    """Runs the ArUco detector named in the table description and draws what it finds."""

    def __init__(self, table_path):
        import cv2
        import yaml
        markers = yaml.safe_load(Path(table_path).read_text())['markers']
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, markers['dictionary']))
        self.detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        self.expected = sorted(int(c['id']) for c in markers['corners'])

    def __call__(self, image):
        import cv2
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        seen = [] if ids is None else sorted(int(i) for i in ids.ravel())
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(image, corners, ids, borderColor=(0, 255, 0))
        return seen


def annotate(image, seen, expected, fps):
    import cv2
    lines = [f'HEAD CAMERA (sim)  {image.shape[1]}x{image.shape[0]}  {fps:4.1f} fps']
    if expected is not None:
        lines.append(f'markers seen: {seen or "none"}  of {expected}')
    for i, text in enumerate(lines):
        y = 18 + 18 * i
        cv2.putText(image, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    return image


# --------------------------------------------------------------------------- child process
class _LatestQpos:
    """Reads fixed-size qpos records from stdin in a thread; keeps only the newest."""

    def __init__(self, nq):
        self.size = 8 * nq
        self.latest, self.closed, self.lock = None, False, threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        # Raw os.read, not sys.stdin.buffer: a daemon thread blocked in a buffered
        # read aborts interpreter shutdown.
        fd, pending = sys.stdin.fileno(), b''
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                self.closed = True
                return
            pending += chunk
            whole = len(pending) // self.size * self.size
            if whole:
                with self.lock:
                    self.latest = np.frombuffer(pending[whole - self.size:whole], dtype='<f8').copy()
                pending = pending[whole:]

    def take(self):
        with self.lock:
            qpos, self.latest = self.latest, None
        return qpos


def _child(config):
    import cv2
    import glfw
    import mujoco

    model = mujoco.MjModel.from_xml_path(config['plant_xml'])
    width, height = config['size_wh']
    scale = config['scale']
    if not glfw.init():
        raise RuntimeError('GLFW could not initialize a window for the head camera')
    window = glfw.create_window(int(width * scale), int(height * scale), WINDOW_TITLE, None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError('GLFW could not create the head camera window')
    glfw.make_context_current(window)
    glfw.swap_interval(0)
    renderer = PolicyCameraRenderer(model, config['k'], config['size_wh'], config['raw_size_wh'])
    overlay = MarkerOverlay(config['table']) if config.get('table') else None
    stream = _LatestQpos(config['nq'])
    image = None
    times = []
    while not glfw.window_should_close(window) and not stream.closed:
        qpos = stream.take()
        if qpos is not None:
            image = renderer.render(qpos)
            seen = overlay(image) if overlay else []
            times = [t for t in times if time.perf_counter() - t < 1.] + [time.perf_counter()]
            annotate(image, seen, overlay.expected if overlay else None, len(times))
        if image is not None:
            fb_width, fb_height = glfw.get_framebuffer_size(window)
            if fb_width > 0 and fb_height > 0:
                fit = min(fb_width / width, fb_height / height)
                w, h = max(1, int(width * fit)), max(1, int(height * fit))
                shown = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
                mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, renderer.context)
                full = mujoco.MjrRect(0, 0, fb_width, fb_height)
                mujoco.mjr_rectangle(full, 0., 0., 0., 1.)
                mujoco.mjr_drawPixels(np.ascontiguousarray(np.flipud(shown)).ravel(), None,
                                      mujoco.MjrRect((fb_width - w) // 2, (fb_height - h) // 2, w, h),
                                      renderer.context)
                glfw.swap_buffers(window)
        glfw.poll_events()
        if qpos is None:
            time.sleep(.005)
    glfw.terminate()


if __name__ == '__main__':
    _child(json.loads(sys.argv[1]))
