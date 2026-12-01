import numpy as np

BASE_BODIES = ('mobile_base', 'maver_x4_asm_maver_x4', 'maver_x4_asm_robot_', 'maver_x4_asm_URDF_base_link',
               'maver_x4_asm_URDF_link_1')


def _base_points(model, data, below_z):
    """World corners of the base geoms' bounding boxes that lie below ``below_z``."""
    points = []
    for g in range(model.ngeom):
        name = model.body(model.geom_bodyid[g]).name
        if not name.startswith(BASE_BODIES):
            continue
        center, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        corners = center + half * np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        world = data.geom_xpos[g] + corners @ data.geom_xmat[g].reshape(3, 3).T
        points.append(world[world[:, 2] < below_z])
    return np.concatenate(points) if points else np.empty((0, 3))


def base_radius_between(model, data, z_low, z_high, origin_xy):
    """Radius around the base origin covering, at any yaw, the base and column geoms whose height range
    overlaps z_low..z_high (e.g. the tabletop slab). Arms are not included."""
    points = []
    for g in range(model.ngeom):
        if not model.body(model.geom_bodyid[g]).name.startswith(BASE_BODIES):
            continue
        center, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        corners = center + half * np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        world = data.geom_xpos[g] + corners @ data.geom_xmat[g].reshape(3, 3).T
        if world[:, 2].min() < z_high and world[:, 2].max() > z_low:
            points.append(world)
    if not points:
        raise ValueError("No base geometry in the given height band")
    return float(np.linalg.norm(np.concatenate(points)[:, :2] - np.asarray(origin_xy, dtype=float), axis=1).max())


def base_front_x(model, data, below_z):
    """Largest world x of the base below ``below_z``: how far it reaches forward when facing +x."""
    points = _base_points(model, data, below_z)
    return float(points[:, 0].max()) if len(points) else -np.inf


def base_footprint_radius(model, data, below_z, origin_xy):
    """Radius of the circle around the base origin that covers the base below ``below_z`` at any yaw.

    This is the keep-out footprint: with the sim model it is the distance to the back corners
    (about 0.40 m), not the front extent (about 0.31 m), so a turned base stays covered.
    """
    points = _base_points(model, data, below_z)
    if not len(points):
        raise ValueError("No base geometry below the given height")
    return float(np.linalg.norm(points[:, :2] - np.asarray(origin_xy, dtype=float), axis=1).max())
