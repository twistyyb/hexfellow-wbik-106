import numpy as np

BASE_BODIES = ('mobile_base', 'maver_x4_asm_maver_x4', 'maver_x4_asm_robot_', 'maver_x4_asm_URDF_base_link',
               'maver_x4_asm_URDF_link_1')


def base_front_x(model, data, below_z):
    front = -np.inf
    for g in range(model.ngeom):
        name = model.body(model.geom_bodyid[g]).name
        if not name.startswith(BASE_BODIES):
            continue
        center, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        corners = center + half * np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        world = data.geom_xpos[g] + corners @ data.geom_xmat[g].reshape(3, 3).T
        world = world[world[:, 2] < below_z]
        if len(world):
            front = max(front, world[:, 0].max())
    return front
