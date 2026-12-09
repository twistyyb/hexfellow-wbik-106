import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import detect_object_zed as D  # noqa: E402
from hexfellow_deploy.wiping.mono_objects import project  # noqa: E402


def scene(x, y, r=.035, height=.09, shaded=True):
    """A grey cylinder at (x, y) on a white table seen from 1.0 m up, tilted down: the camera's R maps table to camera."""
    k = np.array([[1000., 0., 640.], [0., 1000., 360.], [0., 0., 1.]])
    tilt = np.radians(50)
    R = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]]) @ np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
    t = -R @ np.array([-.9, 0., .9])
    angles = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    ring = np.c_[x + r * np.cos(angles), y + r * np.sin(angles)]
    pts = np.vstack([np.c_[ring, np.zeros(60)], np.c_[ring, np.full(60, height)]])
    px, _ = project(pts, k, R, t)
    image = np.full((720, 1280, 3), 245, np.uint8)
    hull = cv2.convexHull(np.round(px).astype(np.int32))
    cv2.fillConvexPoly(image, hull, (100, 100, 100))
    if shaded:                                   # a dark wall side in the same grey family, and a white-out top
        left = hull[:, 0, 0].min() + (hull[:, 0, 0].max() - hull[:, 0, 0].min()) // 2
        image[:, left:][np.all(image[:, left:] == 100, axis=2)] = (70, 72, 74)
    return image, k, R, t


def test_fit_recovers_the_axis_within_a_centimetre_even_with_a_shaded_side():
    spec = dict(D.OBJECTS['tube'])
    for x, y in ((.1, .05), (-.05, -.1)):
        image, k, R, t = scene(x, y)
        fit = D.fit_cylinder(image, k, R, t, (x + .03, y - .03), spec, D.GREY_HSV)
        assert fit is not None
        assert np.hypot(fit[0] - x, fit[1] - y) < .01
        assert fit[3] > .85
