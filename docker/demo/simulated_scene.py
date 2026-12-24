"""Ray-cast stand-in for the paper's CARLA scene, which is not released.

From the paper: flat road, three 0.5 m cubes with different orientations in front
of the vehicle, sensor of Table I (50 channels, 25 deg vertical field of view, 50 m,
0.01 m precision). From the repository: sensor mounts and crop box (config.yaml),
road height and approximate cube positions (read from the bundled real frames).
Ours: cube yaw angles, elevation range -25 to 0 deg (so that both tilted sensors see
all cubes), 1280 azimuth steps (for about 1850 points per cloud, as in the
paper), Gaussian range noise with sigma 0.01 m.
"""

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from transformPCDs import compute_global_transform

ROAD_HEIGHT = -0.375
CUBES = ((10.0, -2.3, 10.0), (10.0, 0.0, 45.0), (9.8, 1.95, -15.0))


def _scene():
    scene = o3d.t.geometry.RaycastingScene()
    road = o3d.geometry.TriangleMesh.create_box(200, 200, 1)
    road.translate((-100, -100, ROAD_HEIGHT - 1))
    meshes = [road]
    for x, y, yaw in CUBES:
        cube = o3d.geometry.TriangleMesh.create_box(0.5, 0.5, 0.5)
        cube.translate((-0.25, -0.25, 0))
        cube.rotate(Rotation.from_euler("z", yaw, degrees=True).as_matrix(), (0, 0, 0))
        cube.translate((x, y, ROAD_HEIGHT))
        meshes.append(cube)
    for mesh in meshes:
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def simulate(config, frames, seed):
    """Cropped clouds in the vehicle frame, sensor 1 frames then sensor 2 frames."""
    rng = np.random.default_rng(seed)
    elevation = np.radians(np.linspace(-25, 0, 50))
    azimuth = np.linspace(-np.pi, np.pi, 1280, endpoint=False)
    el, az = (g.ravel() for g in np.meshgrid(elevation, azimuth))
    local = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    low, high = np.array(config["min_bound"][0]), np.array(config["max_bound"][0])
    scene = _scene()
    clouds = []
    for sensor in (1, 2):
        mount = config[f"transform_sensor_{sensor}"][0]
        pose = compute_global_transform(mount[3:], mount[:3])
        direction = local @ pose[:3, :3].T
        origin = np.broadcast_to(pose[:3, 3], direction.shape)
        rays = np.hstack([origin, direction]).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        seen = hit < 50
        for _ in range(frames):
            distance = hit[seen] + rng.normal(0, 0.01, seen.sum())
            points = origin[seen] + direction[seen] * distance[:, None]
            inside = np.all((points > low) & (points < high), axis=1)
            clouds.append(points[inside].astype(np.float64))
    return clouds
