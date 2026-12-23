---
venue: IROS
year: 2024
repo: TUMFTM__GMMCalib
url: https://github.com/TUMFTM/GMMCalib
commit: f9eb441
paper: "GMMCalib: Extrinsic Calibration of LiDAR Sensors using GMM-based Joint Registration"
languages: Python
ros: none
upstream_docker: Dockerfile works
replication_files: docker/Dockerfile.demo, docker/demo/{run_demo,evaluation,simulated_scene}.py
base_image: upstream image (python:3.12-slim)
gpu_required: "no"
data: bundled (3 real frame pairs of the paper's vehicle, authors' 2024 result) + synthetic three-cube scene (own ray casting, optional)
demo: authors' gmmcalib.py on their real frames compared with their bundled result, then the paper's random-error test (20 errors, 3 deg / 0.1 m) for GMM and three ICP variants
run_command: docker build -t osrr/tumftm__gmmcalib:upstream -f docker/Dockerfile . && docker build -t osrr/tumftm__gmmcalib:demo -f docker/Dockerfile.demo . && docker run --rm osrr/tumftm__gmmcalib:demo
result: partial
result_detail: "original 2024 code reproduces the authors' bundled calibration exactly (0.00 mm); current code differs by 10.1 mm (limit 5 mm, FAIL); random errors on real frames: current GMM within 2x of Table II (PASS) but 0.024 m vs 0.017 m for point-to-point ICP (FAIL), 2024 GMM 0.007 m; demo prints FAIL; paper's simulation data not released"
fixes: "RERUN=OFF for headless use (viewer cannot start; the SDK can then wait at exit, 4-150 s); no other change to upstream code"
image_size: 2.97 GB
build_minutes: 3
work_minutes: 70
date: "2026-12-23"
---

## Summary

GMMCalib calibrates two LiDARs by registering all their frames jointly to one Gaussian mixture. The upstream
Dockerfile builds and runs as documented. The demo has two parts: a check against the calibration that the authors bundled in
2024, and the paper's random-error test on the authors' three real frame pairs. The result is **partial**, and the demo prints `FAIL`:

- **The original code reproduces the authors' result exactly.** The 2024 function `jgmm`, still in the repository but no
  longer called, gives the bundled calibration to 0.00 mm.
- **The current code gives a slightly different calibration.** It differs by 10.1 mm. The April 2026 rewrite computes the mixture priors
  differently, and this alone explains the difference (see Steps, 4). The current form may well be the correct one: it is the
  one of the JRMPC reference code, on which the method is based.
- **Errors are of the size reported in the paper; the comparison with ICP is not conclusive.** On these three frame pairs point-to-plane ICP and
  GICP return to their own result almost perfectly, and point-to-point ICP is slightly closer to its own result than the current GMM.
  There is no ground truth here, the ICP settings are ours and the frames are few, so this does not contradict the paper.
- **Table II itself could not be repeated.** Its CARLA point clouds (106 frames per sensor) are not public, and only
  3 of the 104 real frame pairs are.

## Repository

- `src/gmmcalib.py` is the entry point; `src/gmm.py` and `src/gmm_base.py` hold the current EM code; `src/modelgenerator.py`
  holds the original `jgmm`.
- `data/`: 3 frame pairs from two Ouster OS1-128 (131072 points each), three 0.5 m cubes at about 10 m. This matches the
  paper's real-world setup. About 2175 points per frame remain after the crop (paper: about 1400 on average over its 104 pairs).
- `output/gmmcalib_result.pkl`: the authors' result. The version of March 2024 (commit `ba2975d`) comes from GMMCalib. The version
  at HEAD has 1000 centres, so it is from another configuration (CADCalib?) that is not documented; it was not used.
- CADCalib (`--method cad_calib`, April 2026) is a later method and not in the paper.
- The ICP baselines, their settings, and the evaluation scripts of the paper are not in the repository.

## Steps

1. **Criterion, written before the first run.** Paper reference: Table II, GMM row.
   - A: the default run at HEAD matches the bundled 2024 result within 5 mm and 0.1 deg. The 2024 averaging formula is applied, because
     upstream corrected that formula in October 2024.
   - B: with random errors added to the real sensor-2 frames, the mean absolute GMM error is within 2x of Table II on all six axes.
   - C: in the same trials, the GMM translation error is lower than that of point-to-point ICP (paper: 0.036 against 0.310 m).
   - PASS needs A, B and C. The ICP settings were fixed before the trials: maximum distance 0.5 and 1.0 m, with the better one used for C.
2. **Upstream image.** Built unchanged in 2 min 18 s. The default command worked first time, with two notes for headless use:
   - The Rerun viewer needs a display (`neither WAYLAND_DISPLAY nor WAYLAND_SOCKET nor DISPLAY is set`). The calibration still
     finishes, but the program then waited 150 s for the viewer (only 4 s on a second computer). `RERUN=OFF` avoids this; the authors' CI workflow sets it too.
   - `scripts/run_cad_calib.sh` sets `RERUN=ON` itself, so there the variable has no effect.
3. **First demo run (2 random errors).** A failed: 10.11 mm, 0.042 deg. B and C passed.
4. **Cause of the failure of A.** On the same frames, `jgmm` gives the bundled result to 0.00 mm.
   - In `jgmm`, `sum(den)` runs over an axis of length one (`modelgenerator.py:153`), so every prior is constant at 1/1.1.
   - The current code uses `np.sum(den)` (`gmm.py:222`), which gives normalised priors. The paper has no formula for the priors; it refers to
     JRMPC (its reference [5]), whose Matlab code has the same line. There `sum` of a row vector is a scalar, so the priors are normalised.
   - Forcing the constant priors in the current class gives the bundled translation again to all printed digits, and writing `np.sum(den)` in
     `jgmm` gives the result of the current class (10.109 mm from the bundled one). So this is the only cause.
   - The criterion was not changed. A line A2 and a row "GMM 2024" were added to the demo as information.
5. **Full demo run (20 random errors).** A failed, B passed, C failed.
6. **Stand-in for the simulation (D, not part of PASS).** The clouds are ours: ray casting with the sensor of Table I and three cubes.
   The first version had cubes outside the crop box; that run was stopped before it gave any result, and the scene was corrected.
7. **CADCalib smoke test.** It runs, but two runs gave z = -0.017 m and +0.018 m. The surface sampling is not seeded, and later tests
   confirmed that this is the cause (see the reviewer note).

## Result

Default run (2 CPUs, 18 min 26 s):

```
[demo] our viewer-free call vs authors' command: max translation difference 4.2e-16 m
[demo] A: difference from the authors' bundled 2024 result: 10.11 mm, 0.0418 deg (limits 5 mm, 0.1 deg) -> FAIL
[demo] A2 (information, not in the criterion): the original jgmm() differs by 0.0000 mm, 0.000000 deg
[demo] authors' real frames: 20 random errors, 3 frame pairs, 2175 points per cloud, 892 s
[demo]   GMM error / Table II GMM: 0.09 0.34 1.11 0.17 0.79 0.64
[demo] B: GMM errors within 2x of Table II on all axes -> PASS
[demo] C: GMM translation error 0.024 m, best point-to-point ICP 0.017 m -> FAIL
[demo] RESULT: FAIL (A False, B True, C False)
```

Mean absolute errors (Eq. 4; ICP with 0.5 m maximum distance, 1.0 m is nearly the same):

| Data | Method | roll | pitch | yaw [rad] | x | y | z [m] |
|---|---|---|---|---|---|---|---|
| Paper, Table II (CARLA, 106 frames, 100 errors) | GMM | 0.0033 | 0.0036 | 0.0020 | 0.015 | 0.027 | 0.018 |
| | Point-to-point ICP | 0.0013 | 0.0011 | 0.0269 | 0.088 | 0.297 | 0.013 |
| | Point-to-plane ICP | 0.0004 | 0.0005 | 0.0078 | 0.034 | 0.075 | 0.006 |
| | GICP | 0.0006 | 0.0007 | 0.0139 | 0.072 | 0.179 | 0.009 |
| Authors' real frames (3 pairs, 20 errors) | GMM, current code | 0.0003 | 0.0012 | 0.0022 | 0.003 | 0.021 | 0.011 |
| | GMM, 2024 code | 0.0002 | 0.0004 | 0.0005 | 0.002 | 0.005 | 0.004 |
| | Point-to-point ICP | 0.0000 | 0.0001 | 0.0012 | 0.001 | 0.017 | 0.001 |
| | Point-to-plane ICP | 0.0000 | 0.0000 | 0.0000 | 0.000 | 0.000 | 0.000 |
| | GICP | 0.0000 | 0.0000 | 0.0000 | 0.000 | 0.000 | 0.000 |
| Our stand-in scene (10 frames, 10 errors) | GMM, current code | 0.0002 | 0.0005 | 0.0027 | 0.002 | 0.023 | 0.005 |
| | GMM, 2024 code | 0.0001 | 0.0003 | 0.0009 | 0.002 | 0.008 | 0.003 |
| | Point-to-point ICP | 0.0001 | 0.0005 | 0.0027 | 0.006 | 0.019 | 0.005 |
| | Point-to-plane ICP | 0.0001 | 0.0002 | 0.0007 | 0.001 | 0.007 | 0.002 |
| | GICP | 0.0000 | 0.0001 | 0.0005 | 0.001 | 0.006 | 0.001 |

The rows are not the same experiment, so compare sizes only. On the real frames there is no ground truth: each method is compared with its
own result without the added error. This measures repeatability, not accuracy, and it favours ICP, which can return to the same minimum.

The stand-in scene has ground truth. There the current GMM meets the limits of B, and the mean point distance is 0.007 m for the current GMM,
0.003 m for the 2024 GMM, 0.013 m for point-to-point ICP and 0.002 m for the other two. The large ICP failures of the paper's
Fig. 6 did not occur in either test.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/TUMFTM__GMMCalib.git
cd TUMFTM__GMMCalib
docker build -t osrr/tumftm__gmmcalib:upstream -f docker/Dockerfile .
docker build -t osrr/tumftm__gmmcalib:demo -f docker/Dockerfile.demo .
docker run --rm osrr/tumftm__gmmcalib:demo                                                  # about 18 min on 2 CPUs
docker run --rm osrr/tumftm__gmmcalib:demo python /demo/run_demo.py --trials 2              # short check, about 5 min
docker run --rm osrr/tumftm__gmmcalib:demo python /demo/run_demo.py --sim --trials 10       # stand-in scene, about 20 min
```

No GPU and no download are needed. To keep the per-trial errors, add `-e OUTPUT_DIR=/out -v <folder>:/out` with a folder that uid 1000 can write.

## Limitations / notes

- **C depends on the number of errors.** With `--trials 2` (first run, and a rerun of the final image during review) C passes: GMM 0.024 m
  against 0.038 m for point-to-point ICP. With 20 errors it fails (0.024 against 0.017 m). The 20-error run is the result.
- **Authors' code:** the GMM registration (both versions), data loading, averaging and error formula. **Ours:** the
  random-error loop, the ICP baselines with Open3D and their settings, and the ray-cast scene (cube yaw, elevation range, noise model).
- The paper does not say about which point the random rotations are made; we used the vehicle origin.
- Fewer frames and errors than in the paper (3 or 10 frames per sensor against 106 or 104; 20 or 10 errors against 100). The full protocol
  is about 16 hours by the paper's figure of 10 minutes per run, and its data is not available.
- Is the missing ICP failure due to our ICP settings, the scene or the data? Not known, since the paper gives no ICP settings.
- Figs. 9 and 10 (104 real pairs, validation cube at 16 m) were not repeated.
- The GMM starts from a cube of 444 centres at a position fixed in the code (`gmmcalib.py`), near the authors' targets. Other scenes
  may need another start position.
- `--robust` is declared with `type=bool`, so `--robust 0` also switches it on.
- The EM is deterministic: the authors' command printed the same matrix in each of two direct runs, and the demo's call agrees with it.

## Reviewer note (2026-12-23)

The images were built again and the demo was repeated on a second computer (2 CPUs, no GPU), and the main claims were tested one by one.

- **Default demo (19 min 56 s): the same result.** All the errors in the table agree to the printed digits, and the last line is again
  `RESULT: FAIL (A False, B True, C False)`. The short check (`--trials 2`) gives A False, B True, C True, as before.
- **Priors.** At run time `den` in `jgmm` has shape (1, 444), so `sum(den)` returns 444 values and every prior is 1/1.1:

  | Code | Priors | Difference from the bundled 2024 result |
  |---|---|---|
  | `jgmm`, unchanged | constant 1/1.1 | 0.000 mm |
  | `jgmm` with `np.sum(den)` | normalised | 10.109 mm |
  | current class, unchanged | normalised | 10.109 mm |
  | current class, priors forced to 1/1.1 | constant 1/1.1 | 0.000 mm |
  | current class, priors kept at their initial value 1/(1.1 K) | constant, the default of JRMPC | 5.055 mm |

  The bundled result therefore comes from the constant priors. The paper does not say which version gave its tables.
- **ICP.** The mean hides two different behaviours. In the point distance, point-to-point ICP has a lower median than the current GMM (0.0007 against
  0.0066 m) but twice the maximum (0.024 against 0.012 m): it usually returns to its own result and sometimes ends elsewhere. The paper also
  reports occasional miscalibrations for ICP. With three frame pairs and no ground truth, this cannot confirm or contradict the paper.
- **Rerun.** The long wait at exit did not appear here: without `RERUN=OFF` the default command took 61 s instead of 58 s.
  `scripts/run_cad_calib.sh` sets `RERUN=ON` even when the variable is `OFF` outside (as in the CI workflow): 65 s against 16 s for the same Python command.
- **CADCalib (not in the paper) varies between runs** on the bundled chair data (3 frame pairs). Of 10 default runs, 8 gave translations within 0.05 m of zero and
  2 ended far away (z = 0.27 m; y = 0.43 m). With `--robust 1`, 5 of 8 runs ended at z = 0.25 to 0.33 m. With fixed Open3D and numpy seeds the result is
  repeatable (3 seeds, 2 or 3 runs each, identical), so the random sampling of the centres is the cause. The lines that set the seed are commented out in
  `gmm_initialization.py` (75-77). The README asks for more frames than the three of this example, and more frames may reduce the effect (not tested).
- The bundled pickle at HEAD has 1000 centres, while the default CADCalib command gives 614, so its configuration is still unknown.
