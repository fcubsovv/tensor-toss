# `modeling/` — Complete Zero-to-Hero Guide

> **New recommended replay path (visualization only).** For `.bin`/`.csv` throw
> replays, use `python3 see.py ...` and `modeling/visualization/throw_replay.py`
> (payload-driven Matplotlib replay); see [`docs/REPLAY.md`](../docs/REPLAY.md)
> and the physics in [`docs/THROW_PHYSICS.md`](../docs/THROW_PHYSICS.md).
> The physics/estimation/simulation modules in this guide remain for research
> and backward compatibility and are not used by `see.py`.

Everything you need to **understand, use, debug, modify, and recreate** this two-sensor rigid & morphing inertia modeling pipeline from scratch—including every physical law, every mathematical derivation, every file in the package, every output file generated, and every real-world gotcha.

---

## Table of Contents

1. [The Big Picture (From Zero)](#1-the-big-picture-from-zero)
2. [Fundamental Conventions & Coordinate Frames](#2-fundamental-conventions--coordinate-frames)
3. [End-to-End Architecture & Dataflow](#3-end-to-end-architecture--dataflow)
4. [Every File in `modeling/` & Why It Exists](#4-every-file-in-modeling--why-it-exists)
5. [Every Output File Created & Why You Need It](#5-every-output-file-created--why-you-need-it)
6. [Complete Physics & Math Derivations](#6-complete-physics--math-derivations)
7. [How to Recreate This Pipeline from Scratch](#7-how-to-recreate-this-pipeline-from-scratch)
8. [Step-by-Step Usage Recipes](#8-step-by-step-usage-recipes)
9. [Detailed Modification Guide](#9-detailed-modification-guide)
10. [Debugging & Diagnostics Playbook](#10-debugging--diagnostics-playbook)

---

## 1. The Big Picture (From Zero)

Suppose you toss a physical object into the air with **two small IMU sensors** (accelerometer + gyroscope) taped to it—labeled, say, `sensor 0` and `sensor 1`. While the object flies freely in the air, **no hand is touching it and no external torque acts on it** (ignoring air drag).

This codebase answers **four connected questions** from that raw IMU recording:

1. **How are the two sensors oriented and spaced relative to each other?**
   → Relative rotation $C_1$ and lever-arm offset $r_{01}$ (in meters).
2. **What is the object's shape / rotational inertia tensor $I$?**
   → Symmetric $3 \times 3$ inertia matrix $I$ and its **equivalent solid rectangular box** $(a, b, c)$ that would tumble identically.
3. **Did the object stay rigid, or did its mass distribution change mid-flight?**
   → Compares a constant-inertia model (`const_I`) against a regularized time-varying model (`var_I(t)`), explicitly separating **genuine shape morphing $(a(t), b(t), c(t))$** from **noise** and **principal-axis rotation**.
4. **In a recording with multiple throws, what were the launch speed, impact time, and full 3D arc of each throw?**
   → Splits repeated `rest → launch → flight → impact → settle` cycles and reconstructs $r(t), v(t), q(t), \omega(t)$ plus impact metrics for every throw.

### Two Fundamental Physics Truths (Unobservability Limits)

Before trusting any number, know what pure IMU physics **cannot** observe on its own:

- **Mass / overall scale is unobservable in torque-free tumble.**
  Multiplying $I$ by 2 gives the exact same gyroscope curve $\omega(t)$ because $I\dot{\omega} + \omega \times (I\omega) = 0$ is homogeneous in $I$. Therefore, unless you pass `mass_kg` or `scale_factor`, all tensors are normalized to $\mathrm{tr}(I) = 1.0$, and box dimensions $(a, b, c)$ are **relative proportions** (not absolute meters).
- **Absolute linear position & velocity are unobservable during free fall.**
  In free fall, an accelerometer at the center of mass reads **zero** because gravity pulls the sensor case and its internal proof mass identically. That means you **cannot** integrate a free-fall accelerometer to recover launch velocity $v_0$ or trajectory height without an external spatial anchor (known `r0` + `r_impact`, `height_drop_m`, `explicit_v0`, or an unclipped pre-launch impulse window). Our code explicitly sets `translation_observable = False` whenever that anchor is missing.

---

## 2. Fundamental Conventions & Coordinate Frames

Every module obeys these strict rules so equations never fight each other:

| Concept | Convention Used Everywhere |
| --- | --- |
| **Input CSV schema** | Long format, exact columns: `t_us,sensor,ax_m_s2,ay_m_s2,az_m_s2,gx_rad_s,gy_rad_s,gz_rad_s` |
| **Units** | SI everywhere: microseconds (`t_us`, converted to seconds `t_s`), $\mathrm{m/s^2}$, $\mathrm{rad/s}$, $\mathrm{m}$, $\mathrm{kg}$ |
| **Active sensors** | Any 2 distinct sensor IDs (e.g., `(0, 1)`, `(1, 3)`). Never hardcodes `sensor == 2`. |
| **Body frame (`frame 0`)** | Anchored to `anchor_sensor_id` (defaults to `0` if present, else the smaller sensor ID). |
| **Relative rotation** | $v_1 = C_1 v_0$ maps body-0 vectors to sensor-1 frame. Inverse is $v_0 = R_{10} v_1$ with $R_{10} = C_1^\top$. |
| **Lever arm $r_{01}$** | Vector **from sensor 0 to sensor 1**, expressed in body frame 0 (meters). |
| **World frame** | Right-handed, $Z$-up. Gravity is $g = [0, 0, -9.80665]^\top\ \mathrm{m/s^2}$. |
| **Quaternions** | Scalar-first $q = [w, x, y, z]$, unit norm, representing **body → world** rotation ($v_{\text{world}} = R(q)\,v_{\text{body}}$). |
| **Inertia tensor** | Symmetric $3 \times 3$: $I = \frac{1}{2}(I + I^\top)$. Packed 6-vector order: $\theta = [I_{xx}, I_{yy}, I_{zz}, I_{xy}, I_{xz}, I_{yz}]^\top$. |
| **Principal axes** | Columns of $Q \in SO(3)$ sorted by **ascending** eigenvalues $I_1 \le I_2 \le I_3$, with $\det(Q) = +1$ and sign continuity across time frames. |
| **Architecture purity** | Zero serial, WiFi, socket, BLE, or GUI toolkit imports inside `modeling/`. Optional `matplotlib`/`pillow` are imported lazily inside visualization functions only. |

---

## 3. End-to-End Architecture & Dataflow

```text
  Raw 2-sensor CSV (t_us, sensor, ax..az, gx..gz)
         │
         ▼  ingest/csv_adapter.py
  RawSensorFrame ──► build_uniform_grid() ──► UniformGridFrame (common t_s, dt_s)
         │
         ├──► ingest/preprocessing.py ──► FlightSegment list + ArtifactFlags
         └──► ingest/multi_throw_splitter.py ──► [ThrowSegment_0, ThrowSegment_1, ...]
                                                     │
                                                     ▼  (per throw or primary flight)
  estimation/static_tensor.py
    ├─ estimate_relative_pose()   ──► RelativePoseEstimate (C_1, R_10, q_1, r_01_m)
    └─ solve_static_shape()       ──► StaticInertiaEstimate (const I, BoxDimensions, Identifiability)
                                                     │
                        ┌────────────────────────────┴─────────────────────────┐
                        ▼                                                      ▼
  estimation/windowed_tensor.py                                 estimation/state_space_tv.py
    compute_sliding_inertia()                                     fit_time_varying_inertia()
    merge_window_estimates()                                      decompose_inertia_modes()
                                                                  compute_morph_score()
                                                                               │
                                                                               ▼
                                                                TimeVaryingInertiaEstimate
                                                                (I(t), box_dims(t), residuals, MorphScore)
                        │                                                      │
                        ▼                                                      ▼
  simulation/trajectory_impact.py                               geometry/box_equivalent.py
    estimate_launch_velocity() (v0 + anchor check)              geometry/morph_interpolator.py
    integrate_throw_trajectory() (r, v, q, R)                   geometry/mesh_builder.py
    detect_and_characterize_impact() (peak, dv)                   (vertices, faces, axes, S0/S1 markers)
                        │                                                      │
                        ▼                                                      ▼
  simulation/campaign_trajectories.py                           visualization/
    reconstruct_all_throws()  ──► MultiThrowCampaign              scene_builder.py (FlightScene / CampaignScene)
    align_throws_to_common_origin()                               playback_mpl.py (GIF/MP4/PNG overlay)
    (delegates to rigid_throw.py & morphing_throw.py)             viewer_3d.py     (interactive scrubber)
                        │
                        ▼
  reporting/summary_builder.py & exporters.py
    ├─ Single-throw: comparison_report.json, comparison_report.md, trajectory.csv
    └─ Multi-throw:  campaign_report.json, campaign_summary.csv, campaign_report.md
```

---

## 4. Every File in `modeling/` & Why It Exists

Total: **37 files** (35 Python modules + `requirements.txt` + this `README.md`).

### Package Root
- `modeling/__init__.py` — Re-exports all public dataclasses so callers can import cleanly from `modeling`.
- `modeling/schemas.py` — **Single source of truth for data structures** and numerical guards (`ensure_symmetric_tensor`, `normalize_quaternion`, `pack_symmetric_tensor`, `unpack_symmetric_tensor`, `ModelingError`, `DegenerateDataError`). Prevents dict-key typos and guarantees symmetry/unit-norm invariants across every layer.
- `modeling/requirements.txt` — Core (`numpy`, `scipy`) and optional visualization (`matplotlib`, `pillow`) dependencies.
- `modeling/README.md` — This guide.

### `ingest/` — Turning Messy Raw Logs into Clean Synchronized Arrays
- `ingest/__init__.py` — Exports public ingestion functions.
- `ingest/csv_adapter.py` — Reads long-format CSV, validates exact column names, accepts any 2-sensor subset (never assumes `sensor == 2`), sorts stably by `(t_us, sensor)`, averages duplicate timestamps, intersects both sensors' time ranges, and linearly interpolates onto a single uniform grid `dt_s`.
- `ingest/preprocessing.py` — Classifies every sample into `rest`, `launch`, `flight`, `impact`, or `settle` using smoothed $\|a_0\|$ and $\|\omega_0\|$; flags sensor saturation/clipping ($\pm 16g$, $\pm 2000\ ^\circ/\text{s}$ defaults), time gaps, and robust-MAD derivative spikes.
- `ingest/multi_throw_splitter.py` — Scans a continuous session for multiple throws, merges brief chatter gaps, enforces minimum inter-throw spacing, drops or flags short false triggers (`status="degraded"`), handles non-monotonic timestamps, optionally hooks into `body.experiment.segment.search_flight` if present, and slices non-mutating `pre_launch`, `flight`, and `post_impact` windows.

### `estimation/` — Recovering Pose, Inertia, and Morphing from IMU Physics
- `estimation/__init__.py` — Exports public estimators and diagnostics.
- `estimation/static_tensor.py` — Estimates $C_1$ via weighted Wahba/Kabsch SVD, estimates lever arm $r_{01}$ from relative specific force, builds both differential (`A`) and integral/weak-form Euler matrices, optionally delegates to an external `body` module if installed on `PYTHONPATH`, and solves for trace-normalized static $I$.
- `estimation/windowed_tensor.py` — Alternative non-parametric TV check: fits independent static $I$ matrices on overlapping sliding windows, aligns eigenvector signs across overlaps so axes don't flip $180^\circ$, and Gaussian-blends them onto the time grid.
- `estimation/state_space_tv.py` — **Core morphing estimator**: solves the sparse weak-form angular momentum balance with L2 second-difference smoothness + isotropic group Total Variation (via IRLS) so step morphs stay sharp while gyro noise stays flat. Also implements `decompose_inertia_modes` to separate principal-axis rotation from box-dimension morphing.
- `estimation/diagnostics.py` — Quantifies whether the data actually supports estimating $I$ (`score_identifiability`: rank, condition number, pure-spin ratio, spherical degeneracy) and whether morphing is genuine vs. noise/bias/axis-rotation (`compute_morph_score`).

### `geometry/` — Turning Abstract $3\times 3$ Matrices into 3D Boxes
- `geometry/__init__.py` — Exports geometry helpers.
- `geometry/box_equivalent.py` — Converts principal moments $(I_1, I_2, I_3)$ to solid cuboid edge lengths $(a, b, c)$, checks the triangle inequalities, orthogonally projects infeasible moments onto the nearest physically valid cuboid, flags laminae/spheres as degenerate, and attaches explicit scaling caveats.
- `geometry/morph_interpolator.py` — Shape-preserving PCHIP interpolation of $(a(t), b(t), c(t))$ (prevents cubic spline overshoot into negative lengths!) and `reconstruct_tensor_from_box` for going from box size back to a symmetric $3 \times 3$ tensor.
- `geometry/mesh_builder.py` — `quat_to_rotmat` plus `build_morphing_box_frames`, producing world-frame 8 corner vertices, 12 triangle faces, 12 wireframe edges, principal-axis triads, and sensor `0`/`1` marker positions per frame.

### `simulation/` — Forward Physics Engines & Multi-Throw Reconstruction
- `simulation/__init__.py` — Exports all simulators and reconstructors.
- `simulation/rigid_throw.py` — RK4 quaternion + rigid Euler simulator (`I = const`), `integrate_attitude_from_gyro`, and synthetic dual-IMU specific-force generator.
- `simulation/morphing_throw.py` — RK4 morphing Euler simulator explicitly integrating the internal mass redistribution term $\dot{I}(t)\omega$, plus `build_hybrid_scenario` (`smooth` or `step` logistic transitions with analytic $\dot{I}(t)$).
- `simulation/contact_and_noise.py` — Adds bias, Gaussian noise, and clipping to simulated IMU streams (`apply_sensor_model`) and scores simulated predictions against an observed grid (`score_against_raw_grid`).
- `simulation/trajectory_impact.py` — Per-throw launch velocity estimator (`explicit_v0`, `markers_and_duration` with optional quadratic drag shooting, `height_drop_only`, `impulse_integral`, or `unanchored` with explicit warning), RK4 translational integrator, impact peak/$\Delta v$/clipping detector, and `reconstruct_single_throw`.
- `simulation/campaign_trajectories.py` — Orchestrates `split_throws_from_grid` → per-throw `reconstruct_single_throw` → optional static/TV inertia fits → delegates to `simulate_rigid_flight` / `simulate_morphing_flight`, and provides `align_throws_to_common_origin`.

### `visualization/` — Turning Data into Animations & Interactive Views
- `visualization/__init__.py` — Exports scene builders and viewers.
- `visualization/scene_builder.py` — Packages vertices, faces, axes, sensor markers, signals, and launch `v0` metadata into a backend-agnostic `FlightScene` (single throw or `throw_index` from a campaign) or `CampaignScene` (all throws' arcs overlaid).
- `visualization/playback_mpl.py` — Optional `matplotlib` renderer producing synchronized 3D morphing box + $\omega$/$\|a_0\|$/residual/box-size plots (`render_morph_animation`, saves `.gif` or `.mp4`) and multi-arc 3D overlay PNGs (`render_campaign_overlay`).
- `visualization/viewer_3d.py` — Interactive `matplotlib` viewer that **updates existing mesh vertices in-place** (fast scrubbing without recreating 3D artists), with both a Frame slider and (for campaigns) a Throw slider plus a live `v0` arrow.
- `visualization/throw_replay.py` — Pure payload visualization for the host replay (`vpv.replay.v1`): `build_replay_scene`, `render_throw_replay`, `save_throw_still`; no physics/host imports. Tested by `tests/test_throw_visualization.py`.

### `reporting/` — Reproducible Tables & Export Files
- `reporting/__init__.py` — Exports report builders and exporters.
- `reporting/summary_builder.py` — Computes `ComparisonReport` (`const_I` vs `var_I(t)` MSE/RMSE and reduction %, box min/mean/max, pose residuals, morph/identifiability diagnostics) and campaign per-throw rows (`summarize_campaign`).
- `reporting/exporters.py` — Serializes NumPy-safe JSON, human-readable Markdown, and spreadsheet-ready CSV files (`export_report_*`, `export_trajectory_csv`, `export_campaign_bundle`).

### `examples/` & `tests/`
- `examples/run_throw_example.py` — Ready-to-run CLI script implementing the full single-throw pipeline on `throw_2.csv`.
- `tests/test_modeling.py` — Synthetic tests: (a) 2-sensor CSV loading & arbitrary subset IDs, (b) constant-$I$ + $C_1$ + $r_{01}$ recovery & no fake morphing on rigid flight, (c) smooth/step morphing recovery + regularization ablation, (d) triangle-inequality fallback projection.
- `tests/test_multi_throw.py` — Synthetic tests: (a) 3-throw CSV recovery of $v_0$ and $t_{\text{impact}}$, (b) degraded/clipped/short/unanchored warnings without crashing, (c) common-origin alignment, JSON/CSV/MD bundle export, and campaign/`throw_index` scene assembly.
- `tests/test_throw_visualization.py` — Pure replay-payload contract tests: scene assembly, sensor placement $C_i^\top$, box scale, `inertia`/invalid-mask fallback, PNG/GIF rendering without display.

---

## 5. Every Output File Created & Why You Need It

> **Important distinction**: None of these files are *inputs* to the modeling code. Your **input** is the raw 2-sensor recording (`throw_2.csv`). The files below are **outputs** saved under `outputs/...` so you can inspect, share, plot, or compare experiments without re-running Python.

### Single-Throw Outputs (`run_throw_example.py`)

| File | Format | Why You Need It |
| --- | --- | --- |
| `comparison_report.json` | JSON | Machine-readable record of `const_I` vs `var_I(t)` MSE/RMSE, box min/mean/max, `C_1`/`r_01` residuals, `MorphScore`, `IdentifiabilityScore`, scale caveat, and diagnostic notes. Ideal for comparing multiple throws in scripts or notebooks. |
| `comparison_report.md` | Markdown | Human-readable summary report with formatted tables you can open in VS Code, Obsidian, GitHub, or attach to lab notes. |
| `trajectory.csv` | CSV | Per-frame numeric log (`t_s`, `Ixx..Iyz`, `box_a..c`, `box_feasible`, `axis_rot_rad`, `tv_residual`, `const_residual`, `wx..wz`). Useful for custom plots in Excel, pandas, MATLAB, or Blender/Three.js import. |
| `morph_playback.gif` / `.mp4` | Video/GIF | Created only when `--gif` (or `output_path="...mp4"`) is passed. Visual sanity check showing the rotating & morphing box synchronized with $\omega(t)$, $\|a_0(t)\|$, residual drop, and box dimensions. |

### Multi-Throw Campaign Outputs (`export_campaign_bundle`)

| File | Format | Why You Need It |
| --- | --- | --- |
| `campaign_report.json` | JSON | Full cross-throw summary (`v0` mean/std, `t_impact` mean/std, ok vs degraded counts, mean RMSE reduction) plus every throw's metrics. |
| `campaign_summary.csv` | CSV | One row per throw (`throw_id`, `status`, `anchor_mode`, `translation_observable`, `duration_s`, `v0_x/y/z`, `speed0_m_s`, `t_impact_s`, `r_impact_x/y/z`, `v_impact_x/y/z`, `impact_dv`, `rmse_const_I`, `rmse_var_I`). Built for batch plotting and statistical comparison across throws. |
| `campaign_report.md` | Markdown | Formatted comparison table of the whole session plus campaign-level warnings (e.g., degraded throws or missing spatial anchors). |
| `overlay.png` | PNG | Optional 3D plot from `render_campaign_overlay` showing all throw arcs, launch `v0` arrows, and impact `×` markers in one figure (in either `world` or `common_origin` mode). |

---

## 6. Complete Physics & Math Derivations

### 6.1 Quaternions & Rotation Matrices
A scalar-first unit quaternion $q = [w, x, y, z]$ ($\|q\| = 1$) maps body-frame vectors to world-frame vectors via:
$$R(q) = \begin{bmatrix}
1 - 2(y^2 + z^2) & 2(xy - zw) & 2(xz + yw) \\
2(xy + zw) & 1 - 2(x^2 + z^2) & 2(yz - xw) \\
2(xz - yw) & 2(yz + xw) & 1 - 2(x^2 + y^2)
\end{bmatrix}$$

Hamilton product of $q_1 = [w_1, \mathbf{u}_1]$ and $q_2 = [w_2, \mathbf{u}_2]$:
$$q_1 \otimes q_2 = \bigl[w_1 w_2 - \mathbf{u}_1 \cdot \mathbf{u}_2,\; w_1 \mathbf{u}_2 + w_2 \mathbf{u}_1 + \mathbf{u}_1 \times \mathbf{u}_2\bigr]$$

Since angular velocity $\omega$ is measured **in the body frame**, the attitude ODE is:
$$\dot{q} = \frac{1}{2}\, q \otimes [0, \omega_x, \omega_y, \omega_z]$$
Integrated with classical 4th-order Runge-Kutta (RK4), re-normalizing $q$ at every substep and flipping sign if $q_{k+1}\cdot q_k < 0$ (because $q$ and $-q$ represent the same 3D rotation, flipping avoids artificial jumps during interpolation).

### 6.2 What an Accelerometer Actually Measures
An accelerometer measures **specific force** (non-gravitational acceleration):
$$a_{\text{sensor,body}} = R^\top (a_{\text{COM,world}} - g) + \alpha \times r + \omega \times (\omega \times r)$$
where $r$ is the sensor's position relative to the center of mass (COM), and $\alpha = \dot{\omega}$.

- **At rest**: $a_{\text{COM}} = 0, \omega = 0, \alpha = 0 \implies \|a_{\text{sensor}}\| = \|g\| \approx 9.81\ \mathrm{m/s^2}$.
- **In free fall**: $a_{\text{COM}} = g \implies R^\top(a_{\text{COM}} - g) = 0$, leaving **only** tangential + centripetal lever-arm acceleration:
  $$a_{\text{sensor}} = \alpha \times r + \omega \times (\omega \times r)$$
  *(That's why a sensor mounted far from the COM does NOT read exactly `0.0 m/s²` during a fast tumble!)*

### 6.3 Relative Sensor Pose: $C_1$ (Wahba/Kabsch SVD) & Lever Arm $r_{01}$
Because both sensors are rigidly mounted on the same body, they experience the exact same angular velocity expressed in different frames:
$$\omega_{1,k} = C_1 \omega_{0,k}, \qquad C_1 \in SO(3)$$
To minimize $\sum_k \tilde{w}_k \|\omega_{1,k} - C_1 \omega_{0,k}\|_2^2$ (weighting by angular speed so quiet rest noise doesn't dominate):
$$H = \sum_k \tilde{w}_k \,\omega_{1,k} \omega_{0,k}^\top = U \Sigma V^\top, \qquad d = \mathrm{sign}(\det(U V^\top))$$
$$C_1 = U \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & d \end{bmatrix} V^\top, \qquad R_{10} = C_1^\top$$
*(Setting the third diagonal entry to $d$ guarantees a proper rotation $\det(C_1)=+1$, never a mirror reflection.)*

Next, subtracting sensor 0's specific force from sensor 1's (rotated back into frame 0) cancels $a_{\text{COM}} - g$ **even when the body isn't in free fall**:
$$\Delta a_k = R_{10} a_{1,k} - a_{0,k} = \alpha_{0,k} \times r_{01} + \omega_{0,k} \times (\omega_{0,k} \times r_{01}) = \bigl([\alpha_{0,k}]_\times + [\omega_{0,k}]_\times^2\bigr)\, r_{01}$$
where $[v]_\times = \begin{bmatrix} 0 & -v_z & v_y \\ v_z & 0 & -v_x \\ -v_y & v_x & 0 \end{bmatrix}$. Stacking all $N$ samples gives a linear $3N \times 3$ least-squares problem $M r_{01} = \Delta a$. If the spin axis never changes, $M$ becomes ill-conditioned (`cond >= 1e3`), so we apply mild Tikhonov damping and set `lever_arm_identifiable = False`.

### 6.4 Rigid & Morphing Euler Equations (Why $\dot{I}\omega$ Matters)
In the inertial (world) frame, Newton's rotational law says:
$$\frac{d L_{\text{world}}}{dt} = \tau_{\text{ext,world}}, \qquad L_{\text{world}} = R(t)\, I(t)\, \omega(t)$$
Differentiating using the product rule and $\dot{R} = R[\omega]_\times$:
$$\frac{d}{dt}\bigl(I(t)\omega(t)\bigr) + \omega(t) \times \bigl(I(t)\omega(t)\bigr) = \tau_{\text{ext}}$$
Expanding the time derivative gives the **generalized morphing Euler equation**:
$$\underbrace{I(t)\dot{\omega}(t)}_{\text{angular accel}} + \underbrace{\dot{I}(t)\omega(t)}_{\text{mass redistribution}} + \underbrace{\omega(t) \times (I(t)\omega(t))}_{\text{gyroscopic coupling}} = \tau_{\text{ext}}$$
- When $I$ is **constant** ($\dot{I} = 0$), this reduces to the classical rigid-body equation $\dot{\omega} = I^{-1}(\tau_{\text{ext}} - \omega \times I\omega)$.
- When $I(t)$ **morphs** internally with $\tau_{\text{ext}} = 0$ (e.g., an object extending or retracting arms mid-air), **omitting $\dot{I}\omega$ violates conservation of angular momentum!** Including it keeps $\|L_{\text{world}}(t) - L_{\text{world}}(0)\| / \|L_{\text{world}}(0)\| < 10^{-4}$ in RK4 simulations.

### 6.5 Linearizing Euler's Equation in the 6 Unknowns $\theta$
Because $I$ is symmetric, it has only 6 independent entries:
$$\theta = [I_{xx},\; I_{yy},\; I_{zz},\; I_{xy},\; I_{xz},\; I_{yz}]^\top$$
Expanding $I\omega$:
$$I\omega = \begin{bmatrix} I_{xx}\omega_x + I_{xy}\omega_y + I_{xz}\omega_z \\ I_{xy}\omega_x + I_{yy}\omega_y + I_{yz}\omega_z \\ I_{xz}\omega_x + I_{yz}\omega_y + I_{zz}\omega_z \end{bmatrix} = \underbrace{\begin{bmatrix} \omega_x & 0 & 0 & \omega_y & \omega_z & 0 \\ 0 & \omega_y & 0 & \omega_x & 0 & \omega_z \\ 0 & 0 & \omega_z & 0 & \omega_x & \omega_y \end{bmatrix}}_{L(\omega)}\,\theta$$

Now expanding $\omega \times (I\omega)$ row by row:
- **x-row**: $\omega_y (I\omega)_z - \omega_z (I\omega)_y = -\omega_y\omega_z I_{yy} + \omega_y\omega_z I_{zz} - \omega_x\omega_z I_{xy} + \omega_x\omega_y I_{xz} + (\omega_y^2 - \omega_z^2) I_{yz}$
- **y-row**: $\omega_z (I\omega)_x - \omega_x (I\omega)_z = \omega_x\omega_z I_{xx} - \omega_x\omega_z I_{zz} + \omega_y\omega_z I_{xy} + (\omega_z^2 - \omega_x^2) I_{xz} - \omega_x\omega_y I_{yz}$
- **z-row**: $\omega_x (I\omega)_y - \omega_y (I\omega)_x = -\omega_x\omega_y I_{xx} + \omega_x\omega_y I_{yy} + (\omega_x^2 - \omega_y^2) I_{xy} - \omega_y\omega_z I_{xz} + \omega_x\omega_z I_{yz}$

Written as a matrix $K(\omega)$ such that $\omega \times (I\omega) = K(\omega)\theta$:
$$K(\omega) = \begin{bmatrix}
0 & -\omega_y\omega_z & \omega_y\omega_z & -\omega_x\omega_z & \omega_x\omega_y & \omega_y^2 - \omega_z^2 \\
\omega_x\omega_z & 0 & -\omega_x\omega_z & \omega_y\omega_z & \omega_z^2 - \omega_x^2 & -\omega_x\omega_y \\
-\omega_x\omega_y & \omega_x\omega_y & 0 & \omega_x^2 - \omega_y^2 & -\omega_y\omega_z & \omega_x\omega_z
\end{bmatrix}$$

### 6.6 Why We Use the Weak (Integral) Form Instead of $\dot{\omega}$
Numerical differentiation ($\dot{\omega} \approx \Delta\omega/\Delta t$) divides gyro noise by a tiny $\Delta t$ (e.g., $0.005\ \text{s}$), amplifying noise **200×**. Instead, integrating Euler's equation over $[t_k, t_{k+s}]$ eliminates $\dot{\omega}$ completely by the Fundamental Theorem of Calculus:
$$\int_{t_k}^{t_{k+s}} \frac{d}{dt}(I\omega)\,dt + \int_{t_k}^{t_{k+s}} \omega \times (I\omega)\,dt = 0$$
$$\implies L(\omega_{k+s})\theta_{k+s} - L(\omega_k)\theta_k + \int_{t_k}^{t_{k+s}} K(\omega(t))\theta(t)\,dt = 0$$

- **Static solver** (`solve_static_shape`): $\theta_k = \theta$ is constant, so we compute cumulative trapezoidal integrals of $K(\omega)$, stack all windows into $A$, and find the unit-trace nullspace vector via SVD (`Vt[-1]`, with a KKT constrained fallback if $\mathrm{tr}(v) \approx 0$).
  - **Rank requirement**: Because overall scale is unobservable, a healthy tumble has **rank = 5** (1 null direction). Pure single-axis spin drops rank below 5 (cannot separate moments!).
- **Time-varying solver** (`fit_time_varying_inertia`): stacks all frames $\Theta = [\theta_0, \dots, \theta_{N-1}]^\top \in \mathbb{R}^{6N}$ and applies trapezoidal quadrature over each adjacent pair $(k, k+1)$:
  $$\bigl[-L(\omega_k) + \tfrac{\Delta t}{2}K(\omega_k)\bigr]\theta_k + \bigl[L(\omega_{k+1}) + \tfrac{\Delta t}{2}K(\omega_{k+1})\bigr]\theta_{k+1} = 0$$
  Notice that $\dot{I}\omega$ is captured **automatically** inside $L(\omega_{k+1})\theta_{k+1} - L(\omega_k)\theta_k$ with zero numerical differentiation!

### 6.7 Sparse IRLS Total-Variation + Smoothness Regularization
With $6N$ unknowns and only $3(N-1)$ equations per frame, solving $D_{\text{dyn}}\Theta = 0$ alone would let gyro noise create wild fake morphing. We minimize:
$$\mathcal{J}(\Theta) = \underbrace{\|D_{\text{dyn}}\Theta\|_2^2}_{\text{physics fit}} + \underbrace{w_{\text{smooth}}\|D_2\Theta\|_2^2}_{\text{smooth curve (L2)}} + \underbrace{w_{\text{tv}}\sum_{k=0}^{N-2}\sqrt{\|\theta_{k+1}-\theta_k\|_2^2 + \varepsilon^2}}_{\text{step-preserving sparsity (group TV)}} + \underbrace{w_{\text{prior}}\|\Theta - \Theta_{\text{static}}\|_2^2}_{\text{anchors unobservable dirs}} + \underbrace{w_{\text{trace}}\|C_{\text{tr}}\Theta - \mathbf{1}\|_2^2}_{\text{prevents }\Theta=0\text{ collapse}}$$

- **`D2`** is the block second-difference operator $\theta_{k+1} - 2\theta_k + \theta_{k-1}$ (prefers smooth ramps).
- **`D1`** is the block first-difference operator $\theta_{k+1} - \theta_k$ weighted in **Iteratively Reweighted Least Squares (IRLS)** by:
  $$w_k^{(i)} = \frac{1}{\sqrt{\|\theta_{k+1}^{(i-1)} - \theta_k^{(i-1)}\|_2^2 + \varepsilon^2}}$$
  Small noisy jitters get *huge* weights (squashed flat), while real sudden latch/step jumps get *small* weights (preserved crisply!).
- **Automatic scale invariance**: every user weight (`lambda_smooth`, `lambda_tv`, `lambda_prior`, `lambda_trace`) is multiplied by `mean(diag(D_dyn^T D_dyn))`, so defaults work across slow and fast tosses.
- **`conserve_trace=True`** pins $\mathrm{tr}(I_k) = 1$ at every frame (shape morphing); **`False`** pins only frame 0 (allows isotropic expansion/shrinking).

### 6.8 Equivalent Solid Rectangular Box & Triangle-Inequality Projection
For a uniform solid cuboid of mass $m$ and edges $(a, b, c)$ aligned with principal axes:
$$I_1 = \frac{m}{12}(b^2 + c^2), \qquad I_2 = \frac{m}{12}(a^2 + c^2), \qquad I_3 = \frac{m}{12}(a^2 + b^2)$$
Adding pairs and solving yields the exact inverse:
$$a = \sqrt{\frac{6}{m}(I_2 + I_3 - I_1)}, \qquad b = \sqrt{\frac{6}{m}(I_1 + I_3 - I_2)}, \qquad c = \sqrt{\frac{6}{m}(I_1 + I_2 - I_3)}$$

For real non-negative edge lengths to exist, principal moments must satisfy the **triangle inequalities**:
$$I_i \ge 0, \qquad I_2 + I_3 \ge I_1, \qquad I_1 + I_3 \ge I_2, \qquad I_1 + I_2 \ge I_3$$
*(Why can they fail? Estimation noise, hollow shells, external torque contamination, or a bad spin window.)*

Sorting ascending $I_1 \le I_2 \le I_3$, the only inequality that can fail is $I_1 + I_2 \ge I_3$. If $\delta = I_3 - (I_1 + I_2) > 0$, the half-space boundary $I_1 + I_2 - I_3 = 0$ has normal vector $\mathbf{n} = [1, 1, -1]^\top$ with $\|\mathbf{n}\|^2 = 3$. Therefore the **exact closest feasible solid box** (Euclidean projection) is:
$$I' = I + \frac{\delta}{3}\begin{bmatrix} +1 \\ +1 \\ -1 \end{bmatrix}$$
which sits on the thin-plate (lamina) boundary where $I'_1 + I'_2 = I'_3$ (one box edge $= 0$).

### 6.9 Separating Principal-Axis Rotation from Dimension Morphing & `MorphScore`
If a rigid box simply has its internal mass rotated (or noise rotates eigenvectors), $I(t)$ changes even though box dimensions $(a, b, c)$ are **constant**. So `decompose_inertia_modes` separates the two:

- **Dimension variation norm** (strictly invariant to rotation!):
  $$v_{\text{dim}} = \sqrt{\frac{1}{N}\sum_{k=0}^{N-1}\left\|\frac{d_k - \bar{d}}{\bar{d}}\right\|_2^2}, \qquad d_k = (a_k, b_k, c_k) \text{ from unit-trace } I_k$$
- **Principal-axis rotation angle** (geodesic angle on $SO(3)$ between consecutive sign-aligned eigenframes):
  $$\Delta\phi_k = \arccos\left(\mathrm{clip}\left(\frac{\mathrm{tr}(Q_{k-1}^\top Q_k) - 1}{2},\; -1,\; 1\right)\right)$$
  *(Suppressed when two eigenvalues are within `degeneracy_ratio_threshold=0.03`, because eigenvectors of a sphere or cylinder can spin arbitrarily!)*
- **`MorphScore` ($\in [0, 1]$)**:
  $$\text{imp} = \mathrm{clip}\!\left(\frac{\text{RMSE}_{\text{const}} - \text{RMSE}_{\text{tv}}}{\text{RMSE}_{\text{const}}}, 0, 1\right), \quad g_{\text{noise}} = \mathrm{clip}\!\left(\frac{\text{RMSE}_{\text{const}}/\text{floor} - 1}{3}, 0, 1\right)$$
  $$\text{score} = \mathrm{clip}\!\bigl((0.5\,\text{imp} + 0.5\,s_{\text{dim}})\cdot g_{\text{noise}}\cdot p_{\text{id}}\cdot p_{\text{rot}},\; 0, 1\bigr)$$
  where $s_{\text{dim}} = \mathrm{clip}(v_{\text{dim}} / (3 \cdot 0.05), 0, 1)$, $p_{\text{id}} \in \{0.25, 0.6, 1.0\}$ (penalizes low rank/conditioning/degeneracy), and $p_{\text{rot}} = 0.35$ when axis rotation dominates ($>75\%$) with tiny dimension change ($<0.05$).
  - `morphing_supported`: `score >= 0.55`, `imp >= 0.20`, and `v_dim >= 0.05`.
  - `ambiguous`: `0.28 <= score < 0.55`.
  - `rigid_consistent`: `score < 0.28`.

### 6.10 Launch Velocity $v_0$, Quadratic Drag & Impact $\Delta v$
- **Anchored (`r0`, `r_impact`, flight time $T$) with zero drag**:
  $$r(T) = r_0 + v_0 T + \tfrac{1}{2}g T^2 \implies v_0 = \frac{r_{\text{impact}} - r_0 - \tfrac{1}{2}g T^2}{T}$$
- **With quadratic drag** ($\dot{r} = v,\; \dot{v} = g - c_d \|v\|v$):
  Runs a finite-difference Newton shooting loop around RK4 integration until $\|r(T; v_0) - r_{\text{impact}}\| < 10^{-5}\ \text{m}$.
- **Height-drop only**: solves exact vertical $v_{0,z}$, sets horizontal $v_{0,x}=v_{0,y}=0$, marks `translation_observable = False` with wide horizontal uncertainty (`±2.5 m/s`).
- **Unanchored fallback**: symmetric apex guess $v_0 = [0, 0, -\frac{1}{2}g_z T]$, `translation_observable = False`.
- **Impact impulse**: integrates excess specific force above resting gravity during the impact spike:
  $$\Delta v_{\text{impact}} = \sum_{k \in \text{hits}} \max(0, \|a_{0,k}\| - g_0)\,\Delta t$$

---

## 7. How to Recreate This Pipeline from Scratch

If you wanted to re-implement this entire repository yourself from a blank folder, build and test it in this exact order:

1. **Define types & invariants (`schemas.py`)**: Write dataclasses + `ensure_symmetric_tensor`, `normalize_quaternion`, and `pack/unpack_symmetric_tensor` first so every later file speaks the same contract.
2. **Build geometry round-trip (`box_equivalent.py`, `morph_interpolator.py`)**: Verify `reconstruct_tensor_from_box` ↔ `inertia_to_box_dims` agrees to `< 1e-12`, and test the cone projection on `[0.1, 0.15, 0.75]`.
3. **Build the forward simulator (`rigid_throw.py`, `morphing_throw.py`, `contact_and_noise.py`)**: Without a ground-truth RK4 simulator (checking $\|L_{\text{world}}\|$ stays constant!), it's impossible to debug estimators.
4. **Build CSV ingestion (`csv_adapter.py`, `preprocessing.py`)**: Parse long format, handle arbitrary 2-sensor IDs, deduplicate, intersect overlap, resample linearly, and detect flight regimes.
5. **Build static pose + inertia recovery (`static_tensor.py`)**: Test Wahba $C_1$, lever-arm $r_{01}$, and weak-form SVD on clean synthetic rigid flight first, *then* add noise.
6. **Build TV inertia recovery & diagnostics (`state_space_tv.py`, `diagnostics.py`, `windowed_tensor.py`)**: Verify (a) rigid + noise does **not** trigger morphing, and (b) smooth/step morphing reduces residuals sharply compared to `const_I`.
7. **Add multi-throw campaign support (`multi_throw_splitter.py`, `trajectory_impact.py`, `campaign_trajectories.py`)**: Scan repeated flight arcs, protect against short/clipped/non-monotonic throws, solve $v_0$, and delegate forward checks to step 3's simulators.
8. **Add visualization & reporting (`mesh_builder.py`, `scene_builder.py`, `playback_mpl.py`, `viewer_3d.py`, `summary_builder.py`, `exporters.py`)**: Keep visualization completely decoupled from estimation by passing `FlightScene` / `CampaignScene`.

---

## 8. Step-by-Step Usage Recipes

> **Rule #1**: Always `cd` to the **parent directory** containing `modeling/` (e.g., `vpv_project/`), never inside `modeling/`.

```bash
pip install -r modeling/requirements.txt
```

### Recipe A — Default Synthetic Morphing Simulation (No CSV Needed)

```python
import numpy as np
from modeling.geometry import reconstruct_tensor_from_box
from modeling.simulation import build_hybrid_scenario, apply_sensor_model
from modeling.schemas import SensorModelConfig
from modeling.estimation import solve_static_shape, fit_time_varying_inertia
from modeling.visualization import assemble_flight_scene, render_morph_animation

I_start = reconstruct_tensor_from_box(0.45, 0.16, 0.12, mass_kg=1.0)
I_end   = reconstruct_tensor_from_box(0.16, 0.44, 0.18, mass_kg=1.0)

traj = build_hybrid_scenario(
    I_start, I_end, np.array([4.0, 2.8, 3.6]),
    duration_s=1.4, dt_s=0.005, transition_mode="smooth",
)
grid = apply_sensor_model(traj, SensorModelConfig(accel_noise_std=0.01, gyro_noise_std=0.006, seed=0))

static_est = solve_static_shape(grid)
tv_est = fit_time_varying_inertia(grid, static_estimate=static_est)
scene = assemble_flight_scene(grid, static_est, tv_est, quaternions_world=traj.quaternions)

render_morph_animation(scene, output_path="outputs/demo_morph.gif", fps=25, stride=2, show=True)
```

### Recipe B — Animate Your Own Toss CSV (`throw_2.csv`)

Fastest way (CLI):
```bash
python3 -m modeling.examples.run_throw_example path/to/throw_2.csv --out outputs/throw_2 --gif
```

Python script (rotation-only — no `traj` needed; `assemble_flight_scene` integrates `q(t)` automatically from gyro):
```python
from modeling.ingest import load_two_sensor_csv, build_uniform_grid, detect_flight_regime, get_primary_flight_segment
from modeling.estimation import estimate_relative_pose, solve_static_shape, fit_time_varying_inertia
from modeling.visualization import assemble_flight_scene, render_morph_animation, InteractiveBoxViewer

raw = load_two_sensor_csv("path/to/throw_2.csv")
grid = build_uniform_grid(raw)
lo, hi = get_primary_flight_segment(detect_flight_regime(grid), grid.t_s.size)

pose = estimate_relative_pose(grid, start_idx=lo, end_idx=hi)
static_est = solve_static_shape(grid, start_idx=lo, end_idx=hi, relative_pose=pose)
tv_est = fit_time_varying_inertia(grid, start_idx=lo, end_idx=hi, static_estimate=static_est)
scene = assemble_flight_scene(grid, static_est, tv_est, start_idx=lo, end_idx=hi)

render_morph_animation(scene, show=True)
# Or scrub interactively:
# InteractiveBoxViewer(scene).show()
```

### Recipe C — Inspect Your CSV's Acceleration Before Picking Thresholds

```python
import numpy as np
from modeling.ingest import load_two_sensor_csv, build_uniform_grid

grid = build_uniform_grid(load_two_sensor_csv("path/to/throw_2.csv"))
a_norm = np.linalg.norm(grid.accel_0, axis=1)
print(f"duration={grid.t_s[-1]:.3f}s | dt={grid.dt_s:.5f}s | samples={grid.t_s.size}")
print("||a0|| min/p10/median/p90/max:", np.percentile(a_norm, [0, 10, 50, 90, 100]))
```
If `min ||a0||` is around `4–5 m/s²` (due to off-COM centripetal acceleration or noise), pass `flight_accel_threshold_m_s2=6.0` to `detect_flight_regime` / `split_throws_from_grid`.

### Recipe D — Full Multi-Throw Campaign + Overlay + Export Bundle

```python
import numpy as np
from modeling.ingest import load_two_sensor_csv, build_uniform_grid
from modeling.simulation import reconstruct_all_throws, align_throws_to_common_origin
from modeling.visualization import assemble_campaign_scene, assemble_flight_scene, render_campaign_overlay, InteractiveBoxViewer
from modeling.reporting import export_campaign_bundle

grid = build_uniform_grid(load_two_sensor_csv("session_multi.csv"))
campaign = reconstruct_all_throws(
    grid,
    height_drop_m=0.0,            # or pass per-throw r0=[...], r_impact=[...]
    drag_coeff=0.0,
    fit_inertia=True,
    simulate_models=True,
    min_flight_duration_s=0.12,
    keep_short_degraded=True,
)
aligned = align_throws_to_common_origin(campaign, mode="common_origin")
camp_scene = assemble_campaign_scene(grid, aligned)
export_campaign_bundle(aligned, "outputs/campaign")
render_campaign_overlay(camp_scene, output_path="outputs/campaign/overlay.png", show=True)

# Or scrub across both frames AND throws:
# InteractiveBoxViewer(campaign_scene=camp_scene).show()
```

### Recipe E — Select an Arbitrary 2-Sensor Subset

```python
raw = load_two_sensor_csv("three_sensor_log.csv", sensor_ids=(1, 3), anchor_sensor_id=1)
```

### Recipe F — Run Unit & Integration Tests

```bash
python3 -m unittest modeling.tests.test_modeling -v
python3 -m unittest modeling.tests.test_multi_throw -v
```

---

## 9. Detailed Modification Guide

| What You Want to Change | File & Function | Parameters / Lines to Edit |
| --- | --- | --- |
| **Simulated object shape & mass** | `geometry/morph_interpolator.py` (`reconstruct_tensor_from_box`) | Change `(a, b, c, mass_kg)`. E.g. rod `(0.6, 0.06, 0.06)`, flat plate `(0.35, 0.30, 0.04)`, cube `(0.2, 0.2, 0.2)`. |
| **Custom mid-air morphing curve $I(t)$** | `simulation/morphing_throw.py` (`simulate_morphing_flight`) | Pass any `inertia_fn(t) -> (I_3x3, dI_dt_3x3)`—e.g. sinusoidal breathing, deploy-then-retract, or rotating internal flywheel. Make sure both matrices are symmetric and `I(t)` stays positive definite! |
| **Smooth vs. step transition sharpness** | `simulation/morphing_throw.py` (`build_hybrid_scenario`) | `transition_mode="smooth"` + `transition_width_s` (smaller = sharper), or `transition_mode="step"`, plus `transition_center_s`. |
| **Test impact of omitting $\dot{I}\omega$** | `simulation/morphing_throw.py` (`simulate_morphing_flight`) | Set `include_dI_dt_term=False` and compare `traj.metadata["relative_angular_momentum_drift"]`! |
| **Sensor bias, noise, and saturation** | `schemas.py` (`SensorModelConfig`) + `simulation/contact_and_noise.py` | Tune `accel_bias_m_s2`, `gyro_bias_rad_s`, `accel_noise_std`, `gyro_noise_std`, `accel_clip_m_s2`, `gyro_clip_rad_s`, `seed`. |
| **Static solver: integral vs. differential** | `estimation/static_tensor.py` (`solve_static_shape`) | Toggle `use_integral_form=False` to compare noisy differential $\dot{\omega}$ vs. weak-form quadrature; tune `span_steps` (default `3`). |
| **TV vs. smoothness regularization** | `estimation/state_space_tv.py` (`fit_time_varying_inertia`) | Raise `lambda_smooth` to flatten jitter; keep `lambda_smooth` low (`0.01–0.05`) and raise `lambda_tv` (`0.05–0.3`) to preserve crisp step jumps; set `conserve_trace=False` to permit isotropic volume scaling; raise `gyro_noise_floor` for noisier IMUs. |
| **MorphScore sensitivity** | `estimation/diagnostics.py` (`compute_morph_score`) | Adjust `residual_improvement_threshold` (default `0.20`), `dimension_change_threshold` (`0.05`), or `gyro_noise_floor`. |
| **Flight & throw splitting thresholds** | `ingest/preprocessing.py` & `ingest/multi_throw_splitter.py` | Tune `flight_accel_threshold_m_s2`, `impulse_accel_threshold_m_s2`, `rest_gyro_threshold_rad_s`, `min_flight_duration_s`, `merge_gap_s`, `min_inter_throw_gap_s`. |
| **Drag & launch velocity anchors** | `simulation/trajectory_impact.py` (`estimate_launch_velocity`) | Set `drag_coeff > 0`, provide `r0`/`r_impact`/`height_drop_m`/`explicit_v0`, or enable `use_impulse_fallback=True`. |
| **Colors, FPS, video format, arrow scale** | `visualization/playback_mpl.py` & `viewer_3d.py` | Change `fps`, `stride`, `output_path` (`.gif` uses `pillow`, `.mp4` uses system `ffmpeg`), `alpha`, `facecolor`, `palette`, or `axis_colors`. |
| **Connect external `body/` module** | `estimation/static_tensor.py` (`_try_body_module_solver`) & `ingest/multi_throw_splitter.py` (`_try_body_search_flight`) | Put your `body/` package on `PYTHONPATH`. Verify `static_est.backend` prints `"body.*"` instead of `"modeling.native_weak_form"`. |

---

## 10. Debugging & Diagnostics Playbook

| Error / Symptom | Root Cause | Exact Fix |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'modeling'` | Running Python from *inside* `modeling/` | `cd ..` to the parent folder (`vpv_project/`) first, then run `python3 -m modeling...`. |
| `TypeError: assemble_flight_scene() got an unexpected keyword argument 'v0_vector'` | Your local `modeling/` copy is from before the multi-throw update | Re-copy the latest `modeling/` folder, or omit `v0_vector` / `campaign` / `throw_index`. |
| `IndexError: list index out of range` on `split_throws_from_grid(grid)[0]` | No segment stayed below `3.2 m/s²` for `≥ 0.15s` | Print `||a0||` percentiles (Recipe C). Raise `flight_accel_threshold_m_s2`, lower `min_flight_duration_s`, set `keep_short_degraded=True`, and guard with `if segments:` falling back to `get_primary_flight_segment(...)`. |
| `min ||a0||` stays near `1.0` instead of `0.0–2.0` | Accelerometer CSV is in **`g`**, not `m/s²` | Convert `ax, ay, az` by multiplying by `9.80665` before saving/loading. |
| `min ||a0||` stays around `4–6` during a fast toss | Sensor is mounted far from COM, adding $\omega \times (\omega \times r)$ | Raise `flight_accel_threshold_m_s2` (e.g., `6.0–7.0`). |
| `Expected exactly 2 active sensors` | CSV contains 1 or 3+ sensors | Pass `sensor_ids=(0, 1)` explicitly to `load_two_sensor_csv`. |
| `No temporal overlap between sensor ...` | Sensors recorded at completely disjoint times | Check `t_us` units and clock synchronization between the two devices. |
| `is_identifiable=False` / `is_pure_spin=True` | Toss spun around almost a single axis (rank `< 5`) | Use a toss with multi-axis tumble; check `static_est.identifiability.notes`. |
| `is_feasible=False` on `BoxDimensions` | Noise, hollow body, or external torque violated $I_1 + I_2 \ge I_3$ | Not a crash—code projects to the closest thin-plate cuboid. Inspect `box.violated_inequalities` and `box.projection_residual`. |
| Rigid throw flagged as `morphing_supported` | Regularization too weak or `gyro_noise_floor` too small | Increase `lambda_smooth`/`lambda_tv` and match `gyro_noise_floor` to real sensor noise. |
| `translation_observable=False` | No `r0`+`r_impact` or `explicit_v0` provided | Expected physical limit; supply spatial anchors for true 3D $v_0$. |
| `status="degraded"` on a throw | Short flight, clipped sensor peak, time gap, or truncated end | Read `segment.quality_flags` and `throw.notes`. |
| `ValueError: Unsupported animation format` / ffmpeg missing | Saving `.mp4` without system `ffmpeg` | Use `.gif` (needs `pillow`), or install `ffmpeg` (e.g. `brew install ffmpeg` on macOS). |
| Window freezes or fails on headless server | No display available | Call `render_morph_animation(scene, output_path="out.gif", show=False)`. |
