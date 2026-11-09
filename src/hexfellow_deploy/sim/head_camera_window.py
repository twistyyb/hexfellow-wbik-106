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

Two modes:
  view   (``--head-camera``) the policy image, 640x360, with marker outlines.
  sense  (``--sense-table``) the same camera at a higher resolution, with
         per-marker PnP. Each processed frame is answered with one JSON line on
         stdout: the request's sequence number and the marker poses in the base
         frame (camera pose from forward kinematics), for
         ``wiping.table_sensing.TableEstimator`` in the parent.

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
    """Starts the camera window process and streams joint state to it.

    ``scale`` is the window size as a multiple of the 640x360 policy image.
    With ``sense=True`` the camera renders at ``render_scale`` x 640x360 with the
    given ``exposure``, and ``on_result(message)`` is called from a reader thread
    for every frame the process answers."""

    def __init__(self, scene, table=None, scale=2.0, detect=True, *, sense=False, render_scale=1.,
                 exposure=1., visible=True, on_result=None, base_body=None):
        k = np.asarray(scene.camera_k, dtype=float)
        if sense and not table:
            raise ValueError('table sensing needs the table description (marker layout)')
        config = dict(plant_xml=str(scene.xml_path), nq=int(scene.model.nq), k=k.tolist(),
                      size_wh=list(scene.camera_size_wh), raw_size_wh=list(scene.camera_raw_size_wh),
                      table=str(table) if table and (detect or sense) else None, scale=float(scale),
                      mode='sense' if sense else 'view', render_scale=float(render_scale),
                      exposure=float(exposure), visible=bool(visible), base_body=base_body)
        python = Path(sys.prefix) / 'bin' / 'python'   # plain interpreter, never mjpython
        python = str(python) if python.exists() else sys.executable
        src = str(Path(__file__).resolve().parents[2])
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [src, os.environ.get('PYTHONPATH')])))
        self.nq = config['nq']
        self.on_result = on_result
        self.process = subprocess.Popen([python, '-m', 'hexfellow_deploy.sim.head_camera_window', json.dumps(config)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE if sense else None, env=env)
        if sense:
            threading.Thread(target=self._read_results, daemon=True).start()

    def _read_results(self):
        for line in self.process.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue          # not ours (a library printing to stdout)
            if self.on_result is not None:
                self.on_result(message)

    @property
    def open(self):
        return self.process.poll() is None

    def send(self, qpos, seq=0):
        if not self.open:
            return False
        try:
            self.process.stdin.write(np.r_[float(seq), np.asarray(qpos, dtype=float)].astype('<f8').tobytes())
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
    picture matches the calibrated policy image pixel for pixel. ``scale`` renders
    the same camera at a multiple of the policy resolution (e.g. 2 -> 1280x720,
    3 -> the ZED's native 1920x1080) with intrinsics scaled to match; ``self.k``
    is then the intrinsic matrix of the returned image.

    ``exposure`` scales every light in this renderer's own model copy, like a
    camera's exposure setting. The shared scene lights add up to more than full
    white, which clips the white border around each marker and biases detected
    corners inward (markers look small, so they look too far away); 0.5 keeps
    the markers unclipped. 1.0 leaves the policy image unchanged."""

    def __init__(self, model, k, size_wh, raw_size_wh, scale=1., exposure=1.):
        import mujoco
        self.mujoco = mujoco
        self.model, self.data = model, mujoco.MjData(model)
        k = np.array(k, dtype=float)
        if scale != 1.:
            k[0, 0] *= scale
            k[1, 1] *= scale
            k[0, 2] = (k[0, 2] + .5) * scale - .5
            k[1, 2] = (k[1, 2] + .5) * scale - .5
        self.k = k
        self.width, self.height = (int(round(v * scale)) for v in size_wh)
        self.raw_width, self.raw_height = (int(round(v * scale)) for v in raw_size_wh)
        model.vis.quality.offsamples = 0   # same as sim.scene.policy_renderer
        if exposure != 1.:
            for array in (model.light_diffuse, model.light_ambient, model.light_specular,
                          model.vis.headlight.diffuse, model.vis.headlight.ambient, model.vis.headlight.specular):
                array *= exposure
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.raw_width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, self.raw_height)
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


def annotate(image, seen, expected, fps, extra=()):
    import cv2
    lines = [f'HEAD CAMERA (sim)  {image.shape[1]}x{image.shape[0]}  {fps:4.1f} fps']
    if expected is not None:
        lines.append(f'markers seen: {seen or "none"}  of {expected}')
    lines += list(extra)
    k = image.shape[1] / 640          # keep the text the same size relative to the image
    for i, text in enumerate(lines):
        y = int((18 + 18 * i) * k)
        cv2.putText(image, text, (int(8 * k), y), cv2.FONT_HERSHEY_SIMPLEX, .45 * k, (0, 0, 0), max(1, int(3 * k)), cv2.LINE_AA)
        cv2.putText(image, text, (int(8 * k), y), cv2.FONT_HERSHEY_SIMPLEX, .45 * k, (255, 255, 255), max(1, int(k)), cv2.LINE_AA)
    return image


# --------------------------------------------------------------------------- child process
class _LatestQpos:
    """Reads fixed-size (seq, qpos) records from stdin in a thread; keeps only the newest."""

    def __init__(self, nq):
        self.size = 8 * (nq + 1)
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
        """(seq, qpos) of the newest record not yet taken, or (None, None)."""
        with self.lock:
            record, self.latest = self.latest, None
        return (None, None) if record is None else (int(record[0]), record[1:])


def _child(config):
    import cv2
    import glfw
    import mujoco

    model = mujoco.MjModel.from_xml_path(config['plant_xml'])
    width, height = config['size_wh']
    scale = config['scale']
    sense = config.get('mode') == 'sense'
    if not glfw.init():
        raise RuntimeError('GLFW could not initialize a window for the head camera')
    glfw.window_hint(glfw.VISIBLE, glfw.TRUE if config.get('visible', True) else glfw.FALSE)
    title = WINDOW_TITLE + (' - table sensing' if sense else '')
    window = glfw.create_window(int(width * scale), int(height * scale), title, None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError('GLFW could not create the head camera window')
    glfw.make_context_current(window)
    glfw.swap_interval(0)
    renderer = PolicyCameraRenderer(model, config['k'], config['size_wh'], config['raw_size_wh'],
                                    scale=config.get('render_scale', 1.) if sense else 1.,
                                    exposure=config.get('exposure', 1.) if sense else 1.)
    overlay = MarkerOverlay(config['table']) if config.get('table') and not sense else None
    if sense:
        from hexfellow_deploy.wiping import table_sensing
        detector = table_sensing.MarkerDetector(table_sensing.MarkerLayout.from_yaml(config['table']))
        expected = sorted(detector.layout.centers_table)
        if config.get('base_body') is None:
            from hexfellow_deploy.robot.joints import BASE
            config['base_body'] = BASE
    stream = _LatestQpos(config['nq'])
    image = None
    times = []
    while not glfw.window_should_close(window) and not stream.closed:
        seq, qpos = stream.take()
        if qpos is not None:
            began = time.perf_counter()
            image = renderer.render(qpos)
            times = [t for t in times if time.perf_counter() - t < 1.] + [time.perf_counter()]
            if sense:
                detections = detector.detect(image, renderer.k)
                R, t = table_sensing.camera_in_base(renderer.data, 'policy_rgb', config['base_body'])
                markers = table_sensing.markers_in_base(detections, R, t)
                print(json.dumps(dict(seq=seq, markers=markers, image_wh=[renderer.width, renderer.height],
                                      process_ms=1000 * (time.perf_counter() - began))), flush=True)
                detector.draw(image, detections, renderer.k)
                annotate(image, sorted(d['id'] for d in detections), expected, len(times),
                         [f'id {m["id"]}: {m["distance_m"]:.2f} m, reproj {m["reprojection_px"]:.2f} px'
                          for m in sorted(markers, key=lambda m: m['id'])])
            else:
                seen = overlay(image) if overlay else []
                annotate(image, seen, overlay.expected if overlay else None, len(times))
        if image is not None:
            height, width = image.shape[:2]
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
