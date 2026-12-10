import math

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

from hexfellow_deploy.wiping import mono_objects

K = np.array([[1000., 0., 959.5], [0., 1000., 539.5], [0., 0., 1.]])
TABLE_SIZE = (.5, 2.)


def camera(pitch_deg=40., position=(-.75, 0., .56)):
    c, s = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    R_table_cam = np.array([[0., -s, c], [-1., 0., 0.], [0., -c, -s]])
    R_cam_table = R_table_cam.T
    return R_cam_table, -R_cam_table @ np.asarray(position)


def scene(R, t, boxes=(), patches=()):
    image = np.full((1080, 1920, 3), (60, 65, 70), np.uint8)
    table, _ = mono_objects.project(mono_objects._rectangle(*np.asarray(TABLE_SIZE) / 2), K, R, t)
    cv2.fillPoly(image, [np.round(table).astype(np.int32)], (180, 180, 175))
    for centre, size, yaw, height in list(boxes) + list(patches):
        hull = mono_objects.box_silhouette(centre, size, yaw, height, K, R, t)
        cv2.fillPoly(image, [np.round(hull).astype(np.int32)], (40, 70, 200))
    return image


def test_box_centre_yaw_and_size_from_one_image():
    R, t = camera()
    image = scene(R, t, boxes=[((.05, .2), (.12, .06), .4, .05)])
    boxes = mono_objects.detect_boxes(image, K, R, t, TABLE_SIZE, .05)
    assert len(boxes) == 1
    box = boxes[0]
    assert np.linalg.norm(np.asarray(box['centre_table'][:2]) - (.05, .2)) < .003
    assert abs(box['yaw_table'] - .4) < math.radians(2)
    assert np.allclose(box['size_m'][:2], (.12, .06), atol=.006)


def test_flat_patch_shallower_than_the_parallax_is_not_a_box():
    R, t = camera()
    image = scene(R, t, patches=[((0., -.3), (.05, .05), 0., 0.)])
    assert mono_objects.detect_boxes(image, K, R, t, TABLE_SIZE, .05) == []


def test_box_partly_behind_the_robot_is_withheld():
    R, t = camera()
    image = scene(R, t, boxes=[((.05, .2), (.06, .06), 0., .05)])
    (u, _), = mono_objects.project([[.05, .2, .025]], K, R, t)[0]
    ignore = np.zeros(image.shape[:2], bool)
    ignore[:, int(u):] = True
    assert len(mono_objects.detect_boxes(image, K, R, t, TABLE_SIZE, .05)) == 1
    assert mono_objects.detect_boxes(image, K, R, t, TABLE_SIZE, .05, ignore_px=ignore) == []


def test_green_band_of_a_bottle_gives_its_centre_and_not_its_cap():
    R, t = camera()
    image = scene(R, t)
    for (bottom, top), half, colour in (((.02, .16), .0325, (115, 178, 51)), ((.197, .215), .015, (153, 230, 25))):
        hull = mono_objects.box_silhouette((.05, .2), (2 * half, 2 * half), 0., top, K, R, t, bottom)
        cv2.fillPoly(image, [np.round(hull).astype(np.int32)], colour)
    params = mono_objects.MonoParameters(foreground_hsv=mono_objects.GREEN_HSV, max_side_m=.2,
                                         plane_step_m=.02)
    boxes = mono_objects.detect_boxes(image, K, R, t, TABLE_SIZE, .15, params=params, bottom_m=.03)
    assert len(boxes) == 1
    assert np.linalg.norm(np.asarray(boxes[0]['centre_table'][:2]) - (.05, .2)) < .006


def test_upright_cylinder_centre_from_its_near_edge_and_the_side_seen_against_the_table():
    R, t = camera()
    image = scene(R, t)
    table, _ = mono_objects.project(mono_objects._rectangle(*np.asarray(TABLE_SIZE) / 2), K, R, t)
    cv2.fillPoly(image, [np.round(table).astype(np.int32)], (235, 235, 230))
    centre, radius, height = np.array([-.08, .2]), .03, .09
    camera_xy = (-R.T @ t)[:2]
    away = (centre - camera_xy) / np.linalg.norm(centre - camera_xy)
    angles = np.linspace(0., 2 * math.pi, 72, endpoint=False)
    ring = radius * np.c_[np.cos(angles), np.sin(angles)]
    for part, colour in ((ring, (200, 200, 200)), (ring[ring @ [-away[1], away[0]] <= .005], (90, 90, 95))):
        points = np.concatenate([np.c_[centre + part, np.full(len(part), h)] for h in np.linspace(0., height, 10)])
        hull = cv2.convexHull(mono_objects.project(points, K, R, t)[0].astype(np.float32))
        cv2.fillPoly(image, [np.round(hull).astype(np.int32)], colour)
    params = mono_objects.MonoParameters(foreground_hsv=((0, 0, 0), (180, 70, 185)), min_fill=.6, plane_step_m=.02)
    box, = mono_objects.detect_boxes(image, K, R, t, TABLE_SIZE, .06, params=params, bottom_m=.005)
    found = mono_objects.upright_cylinder_centre(image, box['cells_table'], 2 * radius, (.005, .06), K, R, t)
    assert np.linalg.norm(np.asarray(box['centre_table'][:2]) - centre) > .01
    assert np.linalg.norm(found - centre) < .005
