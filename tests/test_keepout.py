"""Base keep-out geometry around the wiping table (no simulator or solver)."""
from pathlib import Path

import numpy as np
import pytest

from hexfellow_deploy.workspace import activate

WORKSPACE = activate(Path(__file__).resolve().parents[1])
from hexfellow_deploy.wiping.keepout import TableKeepOut, UnderTableKeepOut

RADIUS, MARGIN = 0.3, 0.05


def nominal(**changes):
    keepout = TableKeepOut.from_config(RADIUS, MARGIN)
    return TableKeepOut(**{**keepout.__dict__, **changes})


def brute_force_distance(keepout, xy, samples=4000):
    corners = keepout.polygon()
    edges = [np.linspace(corners[i], corners[(i + 1) % 4], samples) for i in range(4)]
    boundary = np.concatenate(edges)
    distance = np.min(np.linalg.norm(boundary - xy, axis=1))
    local = keepout._rotation.T @ (np.asarray(xy) - keepout.center_xy)
    return -distance if np.all(np.abs(local) <= keepout._half) else distance


def test_nominal_table_matches_the_shared_description():
    keepout = nominal()
    np.testing.assert_allclose(keepout.polygon(), [[.6, -1.], [1.1, -1.], [1.1, 1.], [.6, 1.]], atol=1e-12)
    assert keepout.inflation_m == pytest.approx(RADIUS + MARGIN)


@pytest.mark.parametrize("xy, distance, normal", [
    ((0., 0.), .6, (-1., 0.)),        # start pose, in front of the near side
    ((1.5, .3), .4, (1., 0.)),        # far side
    ((.8, -1.4), .4, (0., -1.)),      # right short side
    ((.8, 1.25), .25, (0., 1.)),      # left short side
    ((.7, 0.), -.1, (-1., 0.)),       # over the table, nearest the near edge
    ((.85, .95), -.05, (0., 1.)),     # over the table, nearest the left edge
])
def test_distance_and_normal_beside_each_side_and_inside(xy, distance, normal):
    keepout = nominal()
    assert keepout.table_distance(xy) == pytest.approx(distance)
    assert keepout.clearance(xy) == pytest.approx(distance - RADIUS - MARGIN)
    np.testing.assert_allclose(keepout.normal(xy), normal, atol=1e-12)


def test_corner_uses_the_corner_point_not_the_nearest_edge():
    keepout = nominal()
    xy = np.array([.5, -1.1])  # diagonally off the near-right corner
    assert keepout.table_distance(xy) == pytest.approx(np.sqrt(.02))
    np.testing.assert_allclose(keepout.closest_point(xy), [.6, -1.], atol=1e-12)
    np.testing.assert_allclose(keepout.normal(xy), np.array([-1., -1.]) / np.sqrt(2), atol=1e-12)
    # Diagonal off the corner, 0.3 m from each edge line: a nearest-edge rule (inflation 0.35 m)
    # would reject it, but it is 0.42 m from the corner itself, so the rounded keep-out allows it.
    diagonal = np.array([.6 - .3, -1. - .3])
    assert keepout.clearance(diagonal) == pytest.approx(.3 * np.sqrt(2) - RADIUS - MARGIN)
    assert keepout.clearance(diagonal) > 0


@pytest.mark.parametrize("yaw", [0., .4, np.pi / 2, -2.5])
def test_distance_matches_brute_force_on_a_rotated_table(yaw):
    keepout = nominal(yaw=yaw, center_xy=(.3, -.2))
    rng = np.random.default_rng(1)
    for xy in rng.uniform(-2., 2., size=(200, 2)):
        assert keepout.table_distance(xy) == pytest.approx(brute_force_distance(keepout, xy), abs=2e-3)


def test_constraint_is_exact_at_the_point_and_conservative_elsewhere():
    rng = np.random.default_rng(2)
    keepout = nominal(yaw=.3)
    for xy in rng.uniform(-1.5, 2.5, size=(200, 2)):
        n, b = keepout.constraint(xy)
        assert np.linalg.norm(n) == pytest.approx(1.)
        assert n @ xy - b == pytest.approx(keepout.clearance(xy))
        # Points that satisfy the half-plane satisfy the true keep-out.
        candidates = rng.uniform(-3., 4., size=(400, 2))
        allowed = candidates[candidates @ n >= b]
        assert all(keepout.clearance(p) >= -1e-9 for p in allowed)


def test_normal_turns_smoothly_around_a_corner():
    keepout = nominal()
    corner = np.array([.6, -1.])
    distance = RADIUS + MARGIN
    # Walk along the near side, around the near-right corner and along the right side.
    path = np.r_[[corner + [-distance, y] for y in np.linspace(.5, 0., 50)],
                 [corner + distance * np.array([-np.cos(a), -np.sin(a)]) for a in np.linspace(0., np.pi / 2, 50)],
                 [corner + [x, -distance] for x in np.linspace(0., .5, 50)]]
    normals = np.array([keepout.normal(p) for p in path])
    steps = np.degrees(np.arccos(np.clip(np.sum(normals[1:] * normals[:-1], axis=1), -1., 1.)))
    assert steps.max() < 3.
    assert np.allclose([keepout.clearance(p) for p in path], 0., atol=1e-9)


def test_on_the_boundary_and_at_the_center():
    keepout = nominal()
    np.testing.assert_allclose(keepout.normal((.6, 0.)), [-1., 0.])
    assert keepout.table_distance((.6, 0.)) == pytest.approx(0.)
    assert keepout.table_distance((.85, 0.)) == pytest.approx(-.25)
    assert np.linalg.norm(keepout.normal((.85, 0.))) == pytest.approx(1.)


@pytest.mark.parametrize("changes", [dict(radius_m=-.1), dict(margin_m=-.01), dict(size_m=(0., 2.)),
                                     dict(center_xy=(np.nan, 0.)), dict(yaw=np.inf)])
def test_rejects_invalid_parameters(changes):
    with pytest.raises(ValueError):
        nominal(**changes)


@pytest.mark.parametrize("xy", [(np.nan, 0.), (0., 0., 0.)])
def test_rejects_invalid_positions(xy):
    with pytest.raises(ValueError):
        nominal().clearance(xy)


def test_footprint_radius_covers_the_back_corners_and_ignores_parts_above_the_table():
    mujoco = pytest.importorskip("mujoco")
    from hexfellow_deploy.wiping.footprint import base_footprint_radius, base_front_x

    # A base like the Maver X4: 0.635 x 0.46 m, origin 8.5 mm ahead of its centre, plus a wide
    # part above table height that must not count.
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body name="mobile_base" pos="0 0 0">
      <geom type="box" pos="-0.0085 0 0.15" size="0.3175 0.23 0.15"/>
      <geom type="box" pos="0 0 1.0" size="0.6 0.6 0.05"/>
    </body></worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert base_front_x(model, data, .75) == pytest.approx(.309)
    assert base_footprint_radius(model, data, .75, (0., 0.)) == pytest.approx(np.hypot(.326, .23))
    # The covering circle holds the footprint at any yaw; the front extent alone does not.
    corners = np.array([[-.326, -.23], [.309, -.23], [.309, .23], [-.326, .23]])
    for yaw in np.radians(np.arange(0, 360, 5)):
        c, s = np.cos(yaw), np.sin(yaw)
        reach = (corners @ np.array([[c, -s], [s, c]]).T)[:, 0].max()
        assert reach <= base_footprint_radius(model, data, .75, (0., 0.)) + 1e-9
    with pytest.raises(ValueError):
        base_footprint_radius(model, data, 0., (0., 0.))


UNDER = UnderTableKeepOut.from_config(0.255, 0.399, 0.05)   # nominal table: near edge x = 0.6, legs at x 0.65/1.05


def test_under_table_the_column_sets_the_distance_along_a_side():
    # Mid-side, far from the legs: only the column (0.255 m) and the margin keep the base back from the edge.
    assert UNDER.clearance([0.6 - 0.335, 0.]) == pytest.approx(0.03)
    assert UNDER.clearance([0.6 - 0.305, 0.]) == pytest.approx(0.)
    assert TableKeepOut.from_config(0.399, 0.05).clearance([0.6 - 0.335, 0.]) < 0   # today's keep-out forbids it


def test_under_table_the_chassis_keeps_clear_of_the_legs():
    leg = np.array([0.65, -0.95])
    xy = leg + [-0.3, -0.3]
    expected = np.linalg.norm([0.3 - 0.025, 0.3 - 0.025]) - 0.399 - 0.05
    assert UNDER.clearance(xy) == pytest.approx(expected)
    n, b = UNDER.constraint(xy)
    assert n @ xy - b == pytest.approx(UNDER.clearance(xy))
    np.testing.assert_allclose(n, [-1 / np.sqrt(2), -1 / np.sqrt(2)], atol=1e-12)


def test_under_table_keep_out_moves_with_another_table():
    table = {"size_m": [0.9, 2.4], "surface_height_m": 0.75, "pose_odometry_xyyaw": [1.05, 0., np.pi / 2]}
    moved = UNDER.for_table(table)
    assert (moved.radius_m, moved.legs[0].radius_m, moved.margin_m) == (0.255, 0.399, 0.05)
    np.testing.assert_allclose(sorted(tuple(np.round(l.center_xy, 9)) for l in moved.legs),
                               sorted([(1.05 - 1.15, -0.4), (1.05 - 1.15, 0.4), (1.05 + 1.15, -0.4), (1.05 + 1.15, 0.4)]),
                               atol=1e-9)
