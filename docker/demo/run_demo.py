"""Headless replication demo of GMMCalib. See docker/Dockerfile.demo for usage."""

import argparse
import json
import multiprocessing
import os
import pickle  # nosec B403 - reads only the authors' result and our own output
import subprocess  # nosec B404 - runs the authors' entry point
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(os.environ.get("GMMCALIB_ROOT", "/app"))
sys.path.insert(0, str(ROOT / "src"))

import evaluation  # noqa: E402
import simulated_scene  # noqa: E402
from data_loader import PCDLoader  # noqa: E402
from error_metrics import rotation_translation_error  # noqa: E402

# Paper, Table II: mean errors in simulation [rad, rad, rad, m, m, m]
TABLE_2 = {
    "GMM": (0.0033, 0.0036, 0.0020, 0.015, 0.027, 0.018),
    "Point ICP": (0.0013, 0.0011, 0.0269, 0.088, 0.297, 0.013),
    "Plane ICP": (0.0004, 0.0005, 0.0078, 0.034, 0.075, 0.006),
    "GICP": (0.0006, 0.0007, 0.0139, 0.072, 0.179, 0.009),
}
# Result bundled by the authors in March 2024 (commit ba2975d, output/gmmcalib_result.pkl)
AUTHORS_2024 = np.array(
    [
        [9.99999101e-01, 1.02013296e-03, 8.70470899e-04, -2.00419343e-02],
        [-1.02021260e-03, 9.99999475e-01, 9.10514298e-05, -6.24217824e-02],
        [-8.70377558e-04, -9.19394133e-05, 9.99999617e-01, 1.67179794e-02],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def say(text):
    print(f"[demo] {text}", flush=True)


def difference(first, second):
    """Translation difference [m] (norm) and rotation angle [deg]."""
    e = rotation_translation_error(first, second)
    angle = np.linalg.norm([e["roll_deg"], e["pitch_deg"], e["yaw_deg"]])
    return float(np.linalg.norm(first[:3, 3] - second[:3, 3])), float(angle)


def authors_command(arguments, folder):
    """Run the unmodified src/gmmcalib.py and return its calibration matrix."""
    command = [sys.executable, str(ROOT / "src" / "gmmcalib.py"), *arguments]
    env = dict(os.environ, RERUN="OFF")
    subprocess.run(  # nosec B603
        command, cwd=folder, env=env, check=True, stdout=subprocess.DEVNULL
    )
    with open(Path(folder) / "output" / "gmmcalib_result.pkl", "rb") as handle:
        return np.asarray(pickle.load(handle)[0])  # nosec B301


def trials(title, clouds, reference, count, workers):
    """Repeat the paper's random-error test and print one row per method."""
    start = time.time()
    tasks = [(seed, clouds, reference) for seed in range(count)]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        results = pool.map(evaluation.one_trial, tasks, chunksize=1)
    points = np.mean([len(c) for c in clouds])
    say(
        f"{title}: {count} random errors, {len(clouds) // 2} frame pairs, "
        f"{points:.0f} points per cloud, {time.time() - start:.0f} s"
    )
    say("  mean absolute error  roll    pitch   yaw [rad]   x      y      z [m]   "
        "point distance mean / max [m]")
    summary = {}
    for name in results[0][1]:
        rows = np.abs(np.vstack([r[1][name] for r in results]))
        mean = rows.mean(axis=0)
        summary[name] = {"mean": mean.tolist(), "max_distance": rows[:, 6].max()}
        say(
            f"  {name:<14} " + "       "
            + " ".join(f"{v:.4f}" + " " for v in mean[:3]) + "   "
            + " ".join(f"{v:.3f} " for v in mean[3:6])
            + f"   {mean[6]:.3f} / {rows[:, 6].max():.3f}"
        )
    return summary, {str(s): r for s, r in results}


def within_twice_table_2(summary):
    ratio = np.array(summary["GMM"]["mean"][:6]) / np.array(TABLE_2["GMM"])
    say("  GMM error / Table II GMM: " + " ".join(f"{r:.2f}" for r in ratio))
    return bool(np.all(ratio <= 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--sim", action="store_true", help="only the stand-in scene")
    parser.add_argument("--sim-frames", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    out = Path(os.environ.get("OUTPUT_DIR") or tempfile.mkdtemp(prefix="gmmcalib_"))
    out.mkdir(parents=True, exist_ok=True)
    config_file = ROOT / "config" / "config.yaml"
    config = yaml.safe_load(config_file.read_text())
    say("paper Table II (CARLA, 106 frames per sensor, 100 errors; data not released):")
    for name, row in TABLE_2.items():
        say(f"  {name:<14} {row}")

    if args.sim:
        clouds = simulated_scene.simulate(config, args.sim_frames, seed=0)
        names = evaluation.run_icps(clouds[:1] + clouds[args.sim_frames:][:1])
        truth = {n: [np.eye(4)] * args.sim_frames for n in ["GMM", "GMM 2024", *names]}
        summary, rows = trials(
            "stand-in simulation (our ray casting, not the authors' data)",
            clouds, truth, args.trials, args.workers,
        )
        good = within_twice_table_2(summary)
        (out / "sim.json").write_text(json.dumps({"summary": summary, "rows": rows}))
        say(f"RESULT (stand-in simulation): {'PASS' if good else 'FAIL'}")
        return 0

    with tempfile.TemporaryDirectory() as folder:
        start = time.time()
        printed = authors_command([], folder)
        say(f"authors' gmmcalib.py on data/ finished in {time.time() - start:.0f} s")
    loader = PCDLoader(str(ROOT / "data"), str(config_file), [1, 2, 3])
    clouds = [np.asarray(p.points) for p in loader.pcds_overlap]
    views = evaluation.run_gmm(clouds)
    ours = np.linalg.inv(np.array(evaluation.pair_transforms(views)))
    say(f"calibration x y z [m]: {np.round(printed[:3, 3], 4)}")
    say(
        "our viewer-free call vs authors' command: max translation difference "
        f"{np.abs(ours[:, :3, 3].mean(axis=0) - printed[:3, 3]).max():.1e} m"
    )
    shift, angle = difference(AUTHORS_2024, evaluation.bundled_2024_formula(views))
    good_a = shift < 0.005 and angle < 0.1
    say(
        f"A: difference from the authors' bundled 2024 result: {shift * 1000:.2f} mm, "
        f"{angle:.4f} deg (limits 5 mm, 0.1 deg) -> {'PASS' if good_a else 'FAIL'}"
    )
    old = evaluation.bundled_2024_formula(evaluation.run_gmm_2024(clouds))
    shift, angle = difference(AUTHORS_2024, old)
    say(
        "A2 (information, not in the criterion): the original jgmm() differs by "
        f"{shift * 1000:.4f} mm, {angle:.6f} deg"
    )

    reference = evaluation.run_all(clouds)
    summary, rows = trials(
        "authors' real frames", clouds, reference, args.trials, args.workers
    )
    good_b = within_twice_table_2(summary)
    say(f"B: GMM errors within 2x of Table II on all axes -> {'PASS' if good_b else 'FAIL'}")
    norms = {n: float(np.linalg.norm(s["mean"][3:6])) for n, s in summary.items()}
    icp = min(v for n, v in norms.items() if n.startswith("Point ICP"))
    good_c = norms["GMM"] < icp
    say(
        f"C: GMM translation error {norms['GMM']:.3f} m, best point-to-point ICP "
        f"{icp:.3f} m -> {'PASS' if good_c else 'FAIL'}"
    )
    (out / "real.json").write_text(json.dumps({"summary": summary, "rows": rows}))
    good = good_a and good_b and good_c
    say(f"RESULT: {'PASS' if good else 'FAIL'} (A {good_a}, B {good_b}, C {good_c})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
