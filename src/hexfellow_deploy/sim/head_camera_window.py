"""A separate window showing the simulated head camera (``policy_rgb``) live.

The interactive viewer owns the main thread under ``mjpython``, and the project
ships ``opencv-python-headless`` (no ``cv2.imshow``), so the camera view runs in
its own Python process with its own GLFW window. The parent streams the plant's
``qpos`` over stdin. Display and perception prototyping only: nothing here
feeds control.

Two jobs, two GL contexts, so perception never stalls the picture:
  preview  (main thread, visible window) renders the head camera straight into
           the window for every state the parent sends, anti-aliased, with the
           calibrated framing (principal point and focal length), and MuJoCo's
           own overlay font, as in the third-person viewer.
  sensing  (background thread, hidden window) renders the exact calibrated
           image with ``PolicyCameraRenderer``: the pipeline of
           ``sim.scene.render_policy_rgb``, no anti-aliasing so depth and edges
           are not blended, optionally at a higher resolution. It detects the
           ArUco markers and, in sense mode, the objects on the table, and hands
           the results to the preview as 3D overlays (marker outlines and axes,
           object boxes) drawn in the scene, so they stay attached to the world.

Modes:
  view   (``--head-camera``) sensing runs on the 640x360 policy image, marker
         outlines only, whenever it is free.
  sense  (``--sense-table``) sensing runs only on requests the parent flags,
         at a higher resolution, with per-marker PnP. Each is answered with one
         JSON line on stdout: the request's sequence number and the marker poses
         in the base frame (camera pose from forward kinematics), for
         ``wiping.table_sensing.TableEstimator``. With ``detect_objects`` it also
         renders depth and returns the objects found on the table
         (``wiping.object_detection``), given the parent's current table
         estimate, which travels with each request.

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
# Request header: seq, sense flag, has_table, table x, y, yaw (base frame), length, width, surface height.
HEADER = 9


# --------------------------------------------------------------------------- parent side
class HeadCameraWindow:
    """Starts the camera window process and streams joint state to it.

    ``scale`` is the window size as a multiple of the 640x360 policy image;
    ``visible=False`` hides it (headless runs). The window floats above other
    windows without taking keyboard focus, at the top-right corner of the
    screen, or with its top-left corner at ``position`` (x, y in screen points).
    With ``sense=True`` the camera renders at ``render_scale`` x 640x360 with the
    given ``exposure``, and ``on_result(message)`` is called from a reader thread
    for every frame the process answers."""

    def __init__(self, scene, table=None, scale=2.0, detect=True, *, sense=False, render_scale=1.,
                 exposure=1., visible=True, on_result=None, base_body=None, detect_objects=False,
                 depth_noise=0., position=None):
        k = np.asarray(scene.camera_k, dtype=float)
        if sense and not table:
            raise ValueError('table sensing needs the table description (marker layout)')
        config = dict(plant_xml=str(scene.xml_path), nq=int(scene.model.nq), k=k.tolist(),
                      size_wh=list(scene.camera_size_wh), raw_size_wh=list(scene.camera_raw_size_wh),
                      table=str(table) if table and (detect or sense) else None, scale=float(scale),
                      mode='sense' if sense else 'view', render_scale=float(render_scale),
                      exposure=float(exposure), visible=bool(visible), base_body=base_body,
                      detect_objects=bool(detect_objects), depth_noise=float(depth_noise),
                      position=None if position is None else [int(v) for v in position])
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

    def send(self, qpos, seq=0, table_base=None, sense=False):
        """Show this state. With sense=True, also sense it and answer with ``seq``
        (sense mode). table_base: the current table estimate in the base frame
        (see object_detection.detect_objects), or None before there is one."""
        if not self.open:
            return False
        header = np.zeros(HEADER)
        header[0], header[1] = seq, float(sense)
        if table_base is not None:
            header[2:] = [1., *table_base['pose_xyyaw'], *table_base['size_m'], table_base['surface_height_m']]
        try:
            self.process.stdin.write(np.r_[header, np.asarray(qpos, dtype=float)].astype('<f8').tobytes())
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
def apply_exposure(model, exposure):
    """Scale every light in this model copy, like a camera's exposure setting."""
    if exposure != 1.:
        for array in (model.light_diffuse, model.light_ambient, model.light_specular,
                      model.vis.headlight.diffuse, model.vis.headlight.ambient, model.vis.headlight.specular):
            array *= exposure


def set_image_frustum(scene, k, width, height):
    """Frame a rendered view exactly like a width x height image with intrinsics k
    (square pixels): the calibrated principal point, as in update_policy_camera,
    without the raw render margin. The viewport must have the image's aspect."""
    for camera in scene.camera:
        unit = camera.frustum_near / k[1, 1]
        camera.frustum_top = (k[1, 2] + .5) * unit
        camera.frustum_bottom = -(height - k[1, 2] - .5) * unit
        camera.frustum_center = ((width - 1) / 2 - k[0, 2]) * unit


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
        apply_exposure(model, exposure)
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
        self.raw_depth = np.empty((self.raw_height, self.raw_width), dtype=np.float32)
        extent = model.stat.extent
        self.znear, self.zfar = model.vis.map.znear * extent, model.vis.map.zfar * extent
        crop_x, crop_y = (self.raw_width - self.width) // 2, (self.raw_height - self.height) // 2
        x = (np.arange(self.width, dtype=np.float32) - self.k[0, 2]) * self.k[1, 1] / self.k[0, 0] + self.k[0, 2] + crop_x
        y = np.arange(self.height, dtype=np.float32) + crop_y
        self.maps = np.meshgrid(x, y)
        self.cx, self.cy = self.k[0, 2] + crop_x, self.k[1, 2] + crop_y

    def render(self, qpos, depth=False):
        """RGB image; with depth=True also metric depth (optical z, metres) on the
        same pixels, as from the ZED's depth aligned to its left image."""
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
        mujoco.mjr_readPixels(self.raw, self.raw_depth if depth else None, self.viewport, self.context)
        rgb = cv2.remap(np.flipud(self.raw), *self.maps, interpolation=cv2.INTER_LINEAR)
        if not depth:
            return rgb
        # OpenGL depth buffer -> metric eye-space z (as mujoco.Renderer does); no MSAA here,
        # so depths are not blended across edges.
        metric = self.znear / (1 - self.raw_depth * (1 - self.znear / self.zfar))
        metric = cv2.remap(np.ascontiguousarray(np.flipud(metric)), *self.maps, interpolation=cv2.INTER_NEAREST)
        return rgb, metric


# --------------------------------------------------------------------------- child process
GREEN = (.1, 1., .2, 1.)
MAGENTA = (1., .1, 1., 1.)
AXIS_COLOURS = ((1., .15, .15, 1.), (.15, 1., .15, 1.), (.2, .4, 1., 1.))
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def _parse(record):
    """(seq, sense, table_base or None, qpos)."""
    table = None
    if record[2] > .5:
        table = dict(pose_xyyaw=record[3:6].tolist(), size_m=record[6:8].tolist(), surface_height_m=float(record[8]))
    return int(record[0]), record[1] > .5, table, record[HEADER:]


class _Requests:
    """Reads (header, qpos) records from stdin in a thread. Keeps the newest record
    for the preview and, separately, the newest one flagged for sensing."""

    def __init__(self, nq):
        self.size = 8 * (nq + HEADER)
        self.preview = self.sense = None
        self.preview_count = 0
        self.closed = False
        self.condition = threading.Condition()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        # Raw os.read, not sys.stdin.buffer: a daemon thread blocked in a buffered
        # read aborts interpreter shutdown.
        fd, pending = sys.stdin.fileno(), b''
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                with self.condition:
                    self.closed = True
                    self.condition.notify_all()
                return
            pending += chunk
            n = len(pending) // self.size
            if not n:
                continue
            records = np.frombuffer(pending[:n * self.size], dtype='<f8').reshape(n, -1).copy()
            pending = pending[n * self.size:]
            with self.condition:
                self.preview = records[-1]
                self.preview_count += n
                flagged = records[records[:, 1] > .5]
                if len(flagged):
                    self.sense = flagged[-1]
                    self.condition.notify_all()

    def latest_preview(self):
        with self.condition:
            return self.preview_count, self.preview

    def wait_sense(self, timeout):
        with self.condition:
            if self.sense is None and not self.closed:
                self.condition.wait(timeout)
            record, self.sense = self.sense, None
            return record


class _Overlay:
    """Latest sensing result for the preview: 3D line segments and text."""

    def __init__(self):
        self.lock = threading.Lock()
        self.segments, self.lines, self.version = [], [], 0

    def set(self, segments, lines):
        with self.lock:
            self.segments, self.lines = segments, lines
            self.version += 1

    def get(self):
        with self.lock:
            return self.version, list(self.segments), list(self.lines)


def _sensing_loop(config, window, requests, overlay, stop):
    """Background thread: exact calibrated render -> detection -> results + overlay."""
    import glfw
    import mujoco
    from hexfellow_deploy.wiping import object_detection, table_sensing
    try:
        glfw.make_context_current(window)
        sense = config['mode'] == 'sense'
        model = mujoco.MjModel.from_xml_path(config['plant_xml'])
        renderer = PolicyCameraRenderer(model, config['k'], config['size_wh'], config['raw_size_wh'],
                                        scale=config['render_scale'] if sense else 1.,
                                        exposure=config['exposure'] if sense else 1.)
        detector = table_sensing.MarkerDetector(table_sensing.MarkerLayout.from_yaml(config['table']))
        expected = sorted(detector.layout.centers_table)
        base_body = config.get('base_body')
        if base_body is None:
            from hexfellow_deploy.robot.joints import BASE as base_body
        noise_rng = np.random.default_rng(0) if config.get('depth_noise') else None
        times, last_seen_count = [], -1
        while not stop.is_set():
            if sense:
                record = requests.wait_sense(.1)
                if record is None:
                    if requests.closed:
                        return
                    continue
            else:
                count, record = requests.latest_preview()
                if record is None or count == last_seen_count:
                    time.sleep(.02)
                    continue
                last_seen_count = count
            seq, _, table_base, qpos = _parse(record)
            began = time.perf_counter()
            detect = sense and config.get('detect_objects') and table_base is not None
            if detect:
                image, depth = renderer.render(qpos, depth=True)
                if noise_rng is not None:      # stereo-like: error grows with range squared
                    depth = depth + noise_rng.standard_normal(depth.shape).astype(np.float32) * config['depth_noise'] * depth ** 2
            else:
                image = renderer.render(qpos)
            detections = detector.detect(image, renderer.k)
            R, t = table_sensing.camera_in_base(renderer.data, 'policy_rgb', base_body)
            markers = table_sensing.markers_in_base(detections, R, t)
            objects = None
            if detect:
                boxes = object_detection.robot_boxes_in_base(renderer.model, renderer.data, base_body)
                objects = object_detection.detect_objects(depth, renderer.k, R, t, table_base, boxes)
            if sense:
                print(json.dumps(dict(seq=seq, markers=markers, objects=objects, image_wh=[renderer.width, renderer.height],
                                      k=renderer.k.tolist(), camera_in_base=dict(R=R.tolist(), t=t.tolist()),
                                      process_ms=1000 * (time.perf_counter() - began))), flush=True)
            # Overlay geometry in the world, through the camera pose of this frame.
            camera = renderer.data.camera('policy_rgb')
            R_world_cam = camera.xmat.reshape(3, 3) @ table_sensing.MUJOCO_FROM_OPTICAL
            c_world = camera.xpos.copy()
            def from_camera(p):
                return np.asarray(p) @ R_world_cam.T + c_world
            segments = []
            corners_marker = detector.layout.object_points().copy()
            corners_marker[:, 2] = .006            # above the marker: PnP heights run a few mm low
            for d in detections:
                corners = from_camera(corners_marker @ d['R_cam_marker'].T + d['t_cam_marker'])
                segments += [(corners[i], corners[(i + 1) % 4], GREEN, .0025) for i in range(4)]
                lift = .006 * d['R_cam_marker'][:, 2]
                origin = from_camera(d['t_cam_marker'] + lift)
                for axis, colour in zip(d['R_cam_marker'].T, AXIS_COLOURS):
                    tip = from_camera(d['t_cam_marker'] + lift + .075 * axis)
                    segments.append((origin, tip, colour, .003))
            for obj in objects or []:
                corners = from_camera((np.asarray(obj['corners_base']) - t) @ R)   # base -> camera -> world
                segments += [(corners[a], corners[b], MAGENTA, .002) for a, b in BOX_EDGES]
            times = [s for s in times if time.perf_counter() - s < 2.] + [time.perf_counter()]
            res = f'{renderer.width}x{renderer.height}'
            # (label, value, detail): detail lines are shown only in a large window.
            lines = [('Sensing', f'{res}, {len(times) / 2:.1f} Hz, {1000 * (time.perf_counter() - began):.0f} ms', False),
                     ('Markers', f'{sorted(d["id"] for d in detections) or "none"} of {expected}', False)]
            lines += [(f'  id {m["id"]}', f'{m["distance_m"]:.2f} m, reprojection {m["reprojection_px"]:.2f} px', True)
                      for m in sorted(markers, key=lambda m: m['id'])]
            if sense and config.get('detect_objects'):
                lines.append(('Objects', 'waiting for a table estimate' if objects is None else
                              f'{len(objects)} on the table (depth)', False))
                for obj in objects or []:
                    l, w, h = obj['size_m']
                    lines.append(('', f'{100 * l:.1f} x {100 * w:.1f} x {100 * h:.1f} cm', True))
            overlay.set(segments, lines)
    except Exception as error:            # keep the preview alive; say why sensing stopped
        overlay.set([], [('Sensing', f'stopped: {error}', False)])
        print(f'head camera sensing stopped: {error!r}', file=sys.stderr, flush=True)


def _place(window, position=None, margin=12):
    """Top-left corner at ``position`` (screen points), or the top-right corner of
    the primary monitor's work area (inside the menu bar and dock), so the window
    sits off to the side of the main viewer, which MuJoCo centres on the screen."""
    import glfw
    if position is not None:
        glfw.set_window_pos(window, int(position[0]), int(position[1]))
        return
    monitor = glfw.get_primary_monitor()
    if not monitor:
        return
    x, y, width, _ = glfw.get_monitor_workarea(monitor)
    window_width, _ = glfw.get_window_size(window)
    left, top, right, _ = glfw.get_window_frame_size(window)
    glfw.set_window_pos(window, x + width - window_width - right - margin, y + top + margin)


def _font_scale(window):
    """The overlay font size the third-person viewer would use on this display."""
    import glfw
    import mujoco
    width, _ = glfw.get_window_size(window)
    fb_width, _ = glfw.get_framebuffer_size(window)
    ratio = fb_width / max(width, 1)
    for limit, scale in ((1.25, 100), (1.75, 150), (2.25, 200), (2.75, 250)):
        if ratio < limit:
            return mujoco.mjtFontScale(scale)
    return mujoco.mjtFontScale.mjFONTSCALE_300


def _child(config):
    import glfw
    import mujoco

    sense = config.get('mode') == 'sense'
    width, height = config['size_wh']
    k = np.asarray(config['k'], dtype=float)
    if not glfw.init():
        raise RuntimeError('GLFW could not initialize a window for the head camera')
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE)          # shown once it is in place
    glfw.window_hint(glfw.SAMPLES, int(config.get('msaa', 4)))
    glfw.window_hint(glfw.FLOATING, glfw.TRUE)           # stays above the main viewer
    glfw.window_hint(glfw.FOCUSED, glfw.FALSE)           # the viewer keeps the keyboard
    glfw.window_hint(glfw.FOCUS_ON_SHOW, glfw.FALSE)
    title = WINDOW_TITLE + (' - table sensing' if sense else '')
    scale = config['scale']
    window = glfw.create_window(int(width * scale), int(height * scale), title, None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError('GLFW could not create the head camera window')
    _place(window, config.get('position'))
    if config.get('visible', True):
        glfw.show_window(window)
    requests = _Requests(config['nq'])
    overlay = _Overlay()
    stop = threading.Event()
    worker = None
    if config.get('table') or sense:
        glfw.default_window_hints()
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        hidden = glfw.create_window(64, 64, 'head camera sensing', None, None)
        if not hidden:
            raise RuntimeError('GLFW could not create the sensing context')
        worker = threading.Thread(target=_sensing_loop, args=(config, hidden, requests, overlay, stop), daemon=True)
        worker.start()

    glfw.make_context_current(window)
    glfw.swap_interval(0)
    model = mujoco.MjModel.from_xml_path(config['plant_xml'])
    # The preview shows what the sensing camera sees, at the same exposure.
    apply_exposure(model, config['exposure'] if sense else 1.)
    data = mujoco.MjData(model)
    context = mujoco.MjrContext(model, _font_scale(window))
    scene = mujoco.MjvScene(model, maxgeom=10000)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = model.camera('policy_rgb').id
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0     # collision hulls are not image content
    option.sitegroup[:] = 0
    title_text = f'HEAD CAMERA | simulated {"table sensing" if sense else "policy_rgb"}'
    shown = (-1, -1, None)
    frames = []
    while not glfw.window_should_close(window) and not requests.closed:
        count, record = requests.latest_preview()
        version, segments, lines = overlay.get()
        fb_width, fb_height = glfw.get_framebuffer_size(window)
        state = (count, version, (fb_width, fb_height))
        if record is not None and state != shown and fb_width > 0 and fb_height > 0:
            shown = state
            data.qpos[:] = record[HEADER:]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_camlight(model, data)
            mujoco.mjv_updateScene(model, data, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
            set_image_frustum(scene, k, width, height)
            for a, b, colour, radius in segments:
                if scene.ngeom >= scene.maxgeom:
                    break
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                    np.asarray(colour, dtype=np.float32))
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, a, b)
                geom.emission = .6
                scene.ngeom += 1
            fit = min(fb_width / width, fb_height / height)       # letterbox to the image's aspect
            w, h = max(1, int(width * fit)), max(1, int(height * fit))
            viewport = mujoco.MjrRect((fb_width - w) // 2, (fb_height - h) // 2, w, h)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, context)
            mujoco.mjr_rectangle(mujoco.MjrRect(0, 0, fb_width, fb_height), 0., 0., 0., 1.)
            mujoco.mjr_render(viewport, scene, context)
            frames = [f for f in frames if time.perf_counter() - f < 1.] + [time.perf_counter()]
            detailed = glfw.get_window_size(window)[1] >= 450     # room for per-marker/object lines
            shown_lines = [(a, b) for a, b, detail in lines if detailed or not detail]
            left = '\n'.join(['Preview'] + [a for a, _ in shown_lines])
            right = '\n'.join([f'{w}x{h} px, {len(frames)} fps'] + [b for _, b in shown_lines])
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, viewport,
                               title_text, '', context)
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, viewport,
                               left, right, context)
            glfw.swap_buffers(window)
        glfw.poll_events()
        time.sleep(.002)
    stop.set()
    if worker is not None:
        worker.join(timeout=2)
    glfw.terminate()


if __name__ == '__main__':
    _child(json.loads(sys.argv[1]))
