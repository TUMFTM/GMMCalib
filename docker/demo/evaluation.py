"""Evaluation helpers for the GMMCalib replication (not the authors' code).

The registration is upstream code, fed exactly as src/gmmcalib.py:calibrate()
feeds it but without the Rerun viewer: "GMM" is the current class src/gmm.py:GMM,
"GMM 2024" is the function src/modelgenerator.py:jgmm that the repository used
until April 2026. They differ in the mixture priors: in jgmm the built-in sum()
runs over an axis of length one, so every prior becomes 1 / (1 + gamma).
The paper compares against Open3D ICP variants whose settings are not published,
so the ICP settings here are ours.
"""

import contextlib
import io

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

import create_gt
import transformPCDs
from error_metrics import rotation_translation_error
from gmm import GMM
from modelgenerator import jgmm

ICP_DISTANCES = (0.5, 1.0)


def initial_centers():
    """Same initial centres as src/gmmcalib.py."""
    box = create_gt.create_init_pc(box_size=(0.5, 0.5, 0.5), num_points=400)
    return box + np.array([9.8, 4.75, 0.38])


def to_matrices(rotations, translations):
    return [
        transformPCDs.homogeneous_transform(np.asarray(r), np.asarray(t).reshape(-1))
        for r, t in zip(rotations, translations)
    ]


def run_gmm(clouds, iterations=100):
    """Return the per-view 4x4 transforms of the joint registration.

    clouds: (N, 3) arrays, first all views of sensor 1, then all of sensor 2.
    """
    gmm = GMM(
        config={},
        V=list(clouds),
        Xin=initial_centers(),
        cad_model=None,
        debug_config={"verbose": False},
        pcd_loader=None,
    )
    for step in range(iterations):
        gmm.em_step(step)
        gmm.iteration += 1
    return to_matrices(gmm.R, gmm.t)


def run_gmm_2024(clouds, iterations=100):
    """The same with the original function of the repository."""
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, history, _ = jgmm(list(clouds), initial_centers(), iterations)
    return to_matrices(*history[-1])


def pair_transforms(views):
    """Sensor-2 to sensor-1 transform of each frame pair (inverse of T_calib)."""
    half = len(views) // 2
    return [np.linalg.inv(views[j]) @ views[half + j] for j in range(half)]


def bundled_2024_formula(views):
    """Mean transform as computed by commit ba2975d, which wrote the first pickle.

    That version used T_2 inv(T_1) and exchanged roll and yaw when averaging.
    Both were changed upstream in October 2024.
    """
    half = len(views) // 2
    calib = [views[half + j] @ np.linalg.inv(views[j]) for j in range(half)]
    roll, pitch, yaw = np.mean(
        [transformPCDs.homogeneous_to_euler(t) for t in calib], axis=0
    )
    shift = np.mean([t[:3, 3] for t in calib], axis=0)
    return transformPCDs.euler_to_homogeneous(*np.rad2deg([yaw, pitch, roll]), shift)


def _cloud(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(20))
    return pcd


def run_icps(clouds):
    """Pairwise Open3D ICP variants, sensor 2 onto sensor 1."""
    reg = o3d.pipelines.registration
    estimators = {
        "Point ICP": (reg.registration_icp, reg.TransformationEstimationPointToPoint),
        "Plane ICP": (reg.registration_icp, reg.TransformationEstimationPointToPlane),
        "GICP": (
            reg.registration_generalized_icp,
            reg.TransformationEstimationForGeneralizedICP,
        ),
    }
    criteria = reg.ICPConvergenceCriteria(max_iteration=200)
    half = len(clouds) // 2
    pcds = [_cloud(c) for c in clouds]
    out = {}
    for distance in ICP_DISTANCES:
        for name, (function, estimator) in estimators.items():
            out[f"{name} {distance}"] = [
                function(
                    pcds[half + j], pcds[j], distance, np.eye(4), estimator(), criteria
                ).transformation
                for j in range(half)
            ]
    return out


def run_all(clouds):
    result = {
        "GMM": pair_transforms(run_gmm(clouds)),
        "GMM 2024": pair_transforms(run_gmm_2024(clouds)),
    }
    result.update(run_icps(clouds))
    return result


def random_error(rng):
    """Paper, Section V-A: up to 3 degrees per angle and 0.1 m per axis."""
    error = np.eye(4)
    error[:3, :3] = Rotation.from_euler(
        "xyz", rng.uniform(-3, 3, 3), degrees=True
    ).as_matrix()
    error[:3, 3] = rng.uniform(-0.1, 0.1, 3)
    return error


def apply(transform, points):
    return points @ transform[:3, :3].T + transform[:3, 3]


def one_trial(task):
    """Disturb sensor 2, register again, return errors per method and pair.

    Columns: roll, pitch, yaw [rad], x, y, z [m] (paper Eq. 4),
    and the mean point distance over the sensor-2 cloud [m].
    """
    seed, clouds, reference = task
    half = len(clouds) // 2
    error = random_error(np.random.default_rng(seed))
    disturbed = clouds[:half] + [apply(error, c) for c in clouds[half:]]
    rows = {}
    for name, estimates in run_all(disturbed).items():
        rows[name] = []
        for j, estimate in enumerate(estimates):
            truth = reference[name][j] @ np.linalg.inv(error)
            e = rotation_translation_error(truth, estimate)
            points = disturbed[half + j]
            gap = np.linalg.norm(apply(truth, points) - apply(estimate, points), axis=1)
            rows[name].append(
                [e["roll_rad"], e["pitch_rad"], e["yaw_rad"], e["dx"], e["dy"], e["dz"]]
                + [gap.mean()]
            )
    return seed, rows
