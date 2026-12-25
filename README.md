# Uncertainty-Triggered, Latency-Aware Digital Twin Synchronisation for a Husky A200–UR5 Mobile Manipulator

[![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros&logoColor=white)](https://docs.ros.org/en/jazzy/)
[![Gazebo](https://img.shields.io/badge/Simulation-Gazebo_Harmonic-F58025?logo=gazebo&logoColor=white)](https://gazebosim.org/docs/harmonic/)
[![MoveIt 2](https://img.shields.io/badge/Motion_Planning-MoveIt_2-009688)](https://moveit.ros.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![External UKF](https://img.shields.io/badge/Estimator-reconfigurable__UKF-6E40C9)](https://github.com/abdulmumeen-abdullahi/reconfigurable_UKF)
[![License](https://img.shields.io/badge/License-All_Rights_Reserved-red)](LICENSE)

A ROS 2 Jazzy simulation, state-estimation, and supervisory control workspace for a **Clearpath Husky A200** mobile base equipped with a **Universal Robots UR5** 6-DOF manipulator operating inside an indoor Gazebo warehouse. The repository integrates robot descriptions, MoveIt 2 configurations, an external reconfigurable Unscented Kalman Filter (`ukf_dt_sync`) for delayed arm joint estimation, a latency-compensated Extended Kalman Filter (`husky_ur5_estimation`) for mobile base localisation, end-effector uncertainty propagation and rule-based digital twin supervision (`husky_ur5_uncertainty`), RViz digital-twin ghost visualisation, and reproducible evaluation datasets.

> [!NOTE]
> **Under review for publication:** This repository supports a research project currently under review for publication and is shared publicly **ONLY** for technical inspection. All rights reserved — see [`LICENSE`](LICENSE).


<img width="1920" height="1080" alt="Husky A200-UR5 Mobile Manipulator in Gazebo Warehouse" src="https://github.com/user-attachments/assets/96a07cd5-7236-48af-ae64-0fd3b18728ca" />

*Husky A200–UR5 mobile manipulator operating inside the simulated Clearpath warehouse environment.*

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Installation and Build](#installation-and-build)
- [Running Simulations and Experiments](#running-simulations-and-experiments)
- [Benchmark Datasets and Analysis](#benchmark-datasets-and-analysis)
- [Research Status and Reproducibility](#research-status-and-reproducibility)
- [Related Repositories and Citation](#related-repositories-and-citation)

---

## Overview

Under degraded or intermittent communication links (constant delay, Gaussian jitter, or periodic burst dropouts), naive digital twins diverge from the physical robot without signalling loss of trustworthiness. This workspace implements an end-to-end simulation testbed to study **when** a mobile manipulator should synchronise with its digital twin—and **when** it should halt—by coupling localisation uncertainty, joint-space prediction uncertainty, filter consistency (NIS), and 3D obstacle clearance.

---

## System Architecture

```mermaid
flowchart TD
    GZ["Gazebo Harmonic Warehouse<br/>(/truth/pose_info, /platform/joint_states)"]
    SS["base_sensor_sim.py<br/>(Delay, jitter, burst & degraded zone)"]
    SG["sync_gate_node.py<br/>(Policy-gated base & arm sync)"]
    EKF["base_estimator_node.py + base_ekf.py<br/>(Latency-compensated EKF)"]
    UKF["ukf_dt_sync<br/>(Reconfigurable N-DOF UKF)"]
    EE["ee_uncertainty_node.py + ee_kinematics.py<br/>(World-frame EE pose & 3-sigma bound)"]
    GEO["shelf_geometry.py<br/>(14 warehouse AABBs, signed distance)"]
    SUP["supervisor_node.py<br/>(CONTINUE / SYNC_REQUEST / HALT)"]
    VIZ["dt_ghost_bridge.py + RViz2<br/>(gt/ vs dt/ frames & /dt/markers)"]
    LOG["base_logger.py & evaluation CSVs<br/>(RMSE, NIS, clearance, sync count)"]

    GZ --> SS
    GZ --> UKF
    SS --> EKF
    EKF --> SG
    UKF --> SG
    EKF --> EE
    UKF --> EE
    EE --> SUP
    GEO --> SUP
    SUP --> SG
    EKF --> VIZ
    UKF --> VIZ
    EE --> VIZ
    SUP --> VIZ
    GZ --> VIZ
    EKF --> LOG
    EE --> LOG
    SUP --> LOG
```

*Data flow from the Gazebo Harmonic warehouse simulation through latency/fault injection, base EKF and manipulator UKF state estimation, world-frame end-effector uncertainty propagation, Axis-Aligned Bounding Box (AABB) clearance supervision, RViz digital-twin ghost visualisation, and automated logging.*

### Supervisory Decision Logic

`supervisor_node.py` publishes discrete operating modes on `/supervisor/mode` (`0: CONTINUE`, `1: SYNC_REQUEST`, `2: HALT`) by evaluating end-effector signed clearance (`evaluate_clearance_belief()` against `WAREHOUSE_OBSTACLES`), the propagated $3\sigma$ uncertainty radius, and filter consistency (NIS). Evaluation runs use the following confirmed parameter set:

- **Safety clearance floor (`d_safe`):** `0.05 m`
- **Sync request margin (`sync_margin`):** `0.08 m`
- **Halt release hysteresis (`halt_hysteresis`):** `0.02 m`
- **NIS threshold (`nis_thresh`):** `7.815`
- **Compared synchronisation policies:** `uncertainty_aware`, `periodic_sync`, `send_on_delta`, and `no_sync`

`periodic_sync_s` and `sod_delta_m` are matched per `(profile, seed)` to the synchronisation budget of the `uncertainty_aware` run via `scripts/run_supervisor_grid.py`.

---

## Repository Structure

External estimator code is decoupled via [`vcstool`](https://github.com/dirk-thomas/vcstool) (`deps.repos`) so core UKF updates remain version-pinned and reproducible.

<details>
<summary><strong>Click to expand the repository layout</strong></summary>

```text
src/
├── deps.repos                       # vcstool manifest pinning external ukf_dt_sync
├── .gitignore                       # Excludes raw timeseries CSVs, build artefacts & scratch runs
├── husky_ur5_description/           # Combined Husky A200 + UR5 URDF/Xacro & visual/collision meshes
│   ├── CMakeLists.txt
│   ├── package.xml
│   ├── meshes/
│   │   ├── husky/                   # Husky A200 .dae / .stl meshes
│   │   └── ur5/                     # UR5 visual (.dae) & collision (.stl) meshes
│   └── urdf/                        # Modular Xacro & URDF definitions (husky/, ur5/, huskyur5.*)
├── husky_ur5_estimation/            # Base EKF, fault simulator, logger & warehouse mission nodes
│   ├── config/
│   │   ├── base_estimation.yaml     # Latency profiles, noise & EKF tuning parameters
│   │   ├── waypoints.yaml           # Recorded initial_pose & 148 transit/dwell warehouse waypoints
│   │   └── arm_tasks.yaml           # Taught UR5 joint poses & named task sequences
│   ├── husky_ur5_estimation/
│   │   ├── base_ekf.py              # Unicycle-model EKF core math
│   │   ├── base_estimator_node.py   # Latency-buffered ROS 2 EKF node
│   │   ├── base_sensor_sim.py       # Delay, jitter, burst, noise & degraded-zone injector
│   │   ├── base_logger.py           # Automated RMSE/NIS/summary CSV logger
│   │   ├── pose_recorder.py         # Teleop TF-to-YAML route & dwell-duration recorder
│   │   ├── warehouse_driver.py      # 10 Hz closed-loop GOTO -> ALIGN -> DWELL base driver
│   │   ├── arm_station_executor.py  # Self-activating station1-station5 UR5 trajectory executor
│   │   ├── arm_teach.py             # Interactive Cartesian IK keyboard pose tuner
│   │   └── station_arm_executor.py  # YAML-driven FollowJointTrajectory station executor
│   ├── launch/
│   │   ├── base_estimation.launch.py
│   │   └── base_experiment.launch.py
│   └── test/                        # pytest unit tests (test_base_ekf.py) & ament lint checks
├── husky_ur5_uncertainty/           # EE uncertainty propagation, clearance & supervisory control
│   ├── husky_ur5_uncertainty/
│   │   ├── ee_kinematics.py         # Mobile-manipulator forward kinematics & Jacobian
│   │   ├── ee_uncertainty_node.py   # Propagated EE pose, 3-sigma bound & ee.csv logging
│   │   ├── shelf_geometry.py        # 14 warehouse AABBs & exact 3D signed-distance checks
│   │   ├── sync_gate_node.py        # Policy-gated delayed base/arm synchronisation
│   │   └── supervisor_node.py       # CONTINUE / SYNC_REQUEST / HALT supervisory controller
│   └── test/                        # ament copyright, flake8 & pep257 checks
├── husky_ur5_gazebo/                # Gazebo Harmonic worlds, 12 models & spawn launch files
│   ├── launch/                      # warehouse.launch.py, ur5_moveit_gazebo.launch.py, ur5_on_riser.launch.py
│   ├── models/                      # 12 SDF/DAE assets (shelves, boxes, pallets, walls, ground, sun)
│   └── worlds/                      # clearpath_warehouse.sdf, table_riser.world
├── husky_ur5_moveit_config/         # MoveIt 2 config for the integrated Husky A200 + UR5
│   ├── config/                      # SRDF, joint/Pilz limits, kinematics, controllers, sensors_3d, RViz
│   └── launch/                      # demo, move_group, moveit_rviz, rsp, controllers, setup_assistant
├── ur5_moveit_config/               # Standalone MoveIt 2 config for isolated UR5 testing
│   ├── config/                      # UR5 SRDF, kinematics, limits, controllers & URDF/Xacro
│   └── launch/                      # Full standalone MoveIt 2 launch suite (incl. warehouse_db)
├── scripts/                         # Evaluation automation, analysis & RViz ghost visualisation
│   ├── run_supervisor_grid.py       # Matched-budget 36-run grid launcher & CSV aggregator
│   ├── analyze_hypothesis.py        # Summary tables, paired seed tests & clearance threshold sweep
│   ├── dt_ghost_bridge.py           # Parallel gt/ vs dt/ TF, JointState & /dt/markers bridge
│   ├── dt_ghost_viz.launch.py       # Dual robot_state_publisher + RViz2 ghost launcher
│   └── dt_ghost.rviz                # RViz2 layout for DT ghost overlay
├── ukf_dt_sync/                     # [Imported via deps.repos] Reconfigurable N-DOF UKF pipeline
└── experiment_results/              # Compact summary CSVs, JSONs & notebooks (raw logs ignored)
    ├── EKF_nis_results.csv          # Base-only EKF NIS summaries (35 runs, 2026-12-04)
    ├── EKF_pred_results.csv         # Base-only EKF vs. dead-reckoning RMSE
    ├── summary.csv                  # Base-only per-run configuration & diagnostics
    ├── UKF_nis_results.csv          # Standalone UR5 UKF NIS across 17 delay horizons
    ├── UKF_pred_results.csv         # Standalone UR5 UKF prediction errors
    ├── results_analysis.ipynb       # Standalone UR5 UKF analysis notebook
    ├── mm_results/                  # Mobile-manipulator EKF/UKF summaries & analysis notebook
    ├── supervisor_ablation/         # 2 burst ablation runs (summary JSON, ee/nis/supervisor CSVs)
    └── supervisor_eval/             # Aggregated matched-budget evaluation summaries
```

</details>

### Package Summary

| Package / Directory | Build Type | Primary Responsibility |
| :--- | :--- | :--- |
| **`husky_ur5_description`** | `ament_cmake` | Kinematic chain (`huskyur5.urdf.xacro`) mounting the UR5 arm on the Clearpath Husky A200 chassis, including visual/collision meshes and `ros2_control` tags. |
| **`husky_ur5_estimation`** | `ament_python` | 3-state $(x, y, \psi)$ base EKF with latency buffering, configurable delay/degradation simulation, NIS/RMSE logging, waypoint recording/replay, and UR5 station task execution. |
| **`husky_ur5_uncertainty`** | `ament_python` | World-frame EE uncertainty propagation, 14-AABB warehouse signed-distance geometry (`shelf_geometry.py`), policy-gated synchronisation (`sync_gate_node.py`), and 3-mode supervisory control (`supervisor_node.py`). |
| **`husky_ur5_gazebo`** | `ament_cmake` | Indoor warehouse world (`clearpath_warehouse.sdf`), tabletop testbed (`table_riser.world`), 12 SDF/DAE model directories, and Gazebo spawn launch scripts. |
| **`husky_ur5_moveit_config`** | `ament_cmake` | MoveIt 2 motion planning, IK, Pilz Cartesian limits, `ros2_controllers.yaml`, and 3D sensor config for the integrated Husky–UR5 mobile manipulator. |
| **`ur5_moveit_config`** | `ament_cmake` | Standalone MoveIt 2 configuration for isolated 6-DOF UR5 trajectory execution and joint-delay experiments. |
| **`ukf_dt_sync`** | `ament_python` | Cloned via `deps.repos` from [`reconfigurable_UKF`](https://github.com/abdulmumeen-abdullahi/reconfigurable_UKF/tree/husky-ur5-sync); provides $N$-DOF UKF forward prediction, delay injection, RViz ghost overlay, and telemetry logging. |
| **`scripts/`** | Utilities | Matched-budget experiment runner (`run_supervisor_grid.py`), hypothesis-testing & safety-sweep script (`analyze_hypothesis.py`), and dual `dt/` vs. `gt/` RViz ghost bridge. |
| **`experiment_results/`** | Data / Analysis | Version-controlled summary CSVs, JSON summaries, and Jupyter notebooks across all five experimental stages. |

---

## Prerequisites

- **OS:** Ubuntu 24.04 LTS (Noble Numbat)
- **Middleware:** ROS 2 Jazzy Jalisco
- **Simulator:** Gazebo Harmonic (`gz sim`) and `ros_gz` bridge packages
- **Motion Planning:** MoveIt 2 (`moveit`, `pilz_industrial_motion_planner`, `ros2_control`, `ros2_controllers`)
- **Tooling & Python:** `python3-vcstool`, Python 3.12

---

## Installation and Build

1. **Create a ROS 2 workspace and clone this repository as `src`:**

   ```bash
   mkdir -p ~/Projects/huskyUr5_ws
   cd ~/Projects/huskyUr5_ws
   git clone https://github.com/abdulmumeen-abdullahi/huskyUr5_ws.git src
   ```

2. **Import external dependencies (`ukf_dt_sync`) with `vcstool`:**

   ```bash
   sudo apt update && sudo apt install -y python3-vcstool
   cd ~/Projects/huskyUr5_ws
   vcs import src < src/deps.repos
   ```

3. **Install ROS dependencies with `rosdep`:**

   ```bash
   cd ~/Projects/huskyUr5_ws
   rosdep update
   rosdep install --from-paths src --ignore-src -r -y
   ```

4. **Build and source the workspace:**

   ```bash
   cd ~/Projects/huskyUr5_ws
   colcon build --symlink-install
   source install/setup.bash
   ```

---

## Running Simulations and Experiments

Always run `source ~/Projects/huskyUr5_ws/install/setup.bash` in each new terminal before launching nodes.

### 1. Spawn the Husky A200–UR5 Warehouse Simulation

```bash
ros2 launch husky_ur5_gazebo warehouse.launch.py
```

Drive the base in a second terminal (`use_stamped_vel: true` requires `TwistStamped` on `/platform/cmd_vel`):

```bash
# Option A: Continuous circular trajectory
ros2 topic pub -r 10 /platform/cmd_vel geometry_msgs/msg/TwistStamped \
  "{twist: {linear: {x: 0.3}, angular: {z: 0.2}}}"

# Option B: Keyboard teleoperation (requires ros-jazzy-teleop-twist-keyboard)
ros2 run teleop_twist_keyboard teleop_twist_keyboard \
  --ros-args -r /cmd_vel:=/platform/cmd_vel -p stamped:=true
```

### 2. Automated Warehouse Mission and Arm Station Execution

With `warehouse.launch.py` running, start the closed-loop waypoint driver (`waypoints.yaml`, 148 stops) and the self-activating UR5 station executor (`arm_station_executor.py`, preferred over the YAML-driven `station_arm_executor.py` script):

```bash
# Terminal 2: Closed-loop base driver (GOTO -> ALIGN -> DWELL)
ros2 run husky_ur5_estimation warehouse_driver

# Terminal 3: Self-activating station1-station5 UR5 trajectory executor
ros2 run husky_ur5_estimation arm_station_executor
```

Optional route-recording and pose-teaching utilities:

```bash
# Record a new teleoperated route and dwell durations to waypoints.yaml (Ctrl+C to save)
ros2 run husky_ur5_estimation pose_recorder

# Interactively tune UR5 poses via Cartesian damped least-squares IK and save to arm_tasks.yaml
ros2 run husky_ur5_estimation arm_teach
```

### 3. Standalone MoveIt 2 and UR5 UKF Pipeline

```bash
# UR5 + MoveIt 2 + Gazebo simulation
ros2 launch husky_ur5_gazebo ur5_moveit_gazebo.launch.py

# Integrated Husky-UR5 MoveIt 2 planning demo
ros2 launch husky_ur5_moveit_config demo.launch.py

# Delayed joint-state N-DOF UKF pipeline & RViz ghost overlay
ros2 launch ukf_dt_sync ukf_pipeline.launch.py
```

### 4. Mobile Base EKF and Full Supervisory Experiment Pipelines

With `warehouse.launch.py` running:

```bash
# Base EKF pipeline only (default: husky_ur5_estimation/config/base_estimation.yaml)
ros2 launch husky_ur5_estimation base_estimation.launch.py

# Override with a custom YAML configuration
ros2 launch husky_ur5_estimation base_estimation.launch.py config:=/path/to/custom_base.yaml

# Full uncertainty-aware supervisory experiment (example: uncertainty_aware policy)
ros2 launch husky_ur5_estimation base_experiment.launch.py \
  config:=/path/to/config.yaml \
  policy:=uncertainty_aware \
  periodic_sync_s:=5.5 \
  sod_delta_m:=1.25

# Pose-teaching mode (launches pose_bridge only alongside the arm setup)
ros2 launch husky_ur5_estimation base_experiment.launch.py teach:=true
```


### 5. Dual Digital-Twin vs. Ground-Truth RViz Visualisation

With the experiment pipeline active (publishing `/robot_description`, `/base/truth_pose`, `/base_estimator/pose`, `/ee/est_pose`, `/ee/uncertainty`, and `/supervisor/mode`):

```bash
cd ~/Projects/huskyUr5_ws/src
ros2 launch scripts/dt_ghost_viz.launch.py
```

This launches parallel `gt/` and `dt/` `robot_state_publisher` nodes alongside `dt_ghost_bridge.py`, rendering a mode-coloured $3\sigma$ uncertainty sphere (green: `CONTINUE`, amber: `SYNC_REQUEST`, red: `HALT`), status label, and 250-point end-effector trail on `/dt/markers`.

### 6. Reproducing the Matched-Budget Evaluation Grid and Analysis

```bash
cd ~/Projects/huskyUr5_ws/src

# Runs constant, jitter & burst profiles across seeds 1-3 and 4 policies (skips completed runs)
python3 scripts/run_supervisor_grid.py

# Prints mean +/- SD tables, paired seed-by-seed comparisons & offline clearance sweep
python3 scripts/analyze_hypothesis.py
```

**Configured grid parameters (`scripts/run_supervisor_grid.py`):**

- `constant`: `delay_mean=0.3 s`, `delay_std=0.0 s`
- `jitter`: `delay_mean=0.3 s`, `delay_std=0.15 s`
- `burst`: `delay_mean=0.1 s`, `delay_std=0.0 s`, `burst_period=20.0 s`, `burst_duration=5.0 s`
- Shared fault overrides: `degraded_zone=[6.5, 13.0, -24.0, 4.0]`, `zone_sigma_gain=4.0`, `duration_s=345.0`, `seeds=[1, 2, 3]`
- Offline raw-clearance threshold sweep (`analyze_hypothesis.py`): `0.05 m`, `0.12 m`, `0.15 m`, `0.18 m`, `0.22 m`

### 7. Running Unit Tests

```bash
cd ~/Projects/huskyUr5_ws
colcon test --packages-select husky_ur5_estimation husky_ur5_uncertainty --event-handlers console_direct+
colcon test-result --verbose
```

---

## Research Status and Reproducibility

- **Simulation-only validation:** All experiments are currently conducted in Gazebo Harmonic with synthetic delay, jitter, burst-dropout, and degraded-zone injection; sim-to-real deployment on physical Husky/UR5 hardware is planned future work.
- **Static obstacle geometry:** `shelf_geometry.py` models the warehouse scene as 14 static axis-aligned bounding boxes (AABBs: `shelf_big_0`–`shelf_big_4`, `shelf_0`–`shelf_7`, and `table0`). Dynamic obstacles and mesh-level collision checking are outside the current scope.
- **Offline clearance sweep caveat:** `analyze_hypothesis.py` evaluates raw clearance (`est >= d_safe` while `true < d_safe`) across `[0.05, 0.12, 0.15, 0.18, 0.22] m` without subtracting `r_3sigma` in the offline sweep loop; online supervision in `evaluate_clearance_belief()` evaluates `d_est - r_3sigma >= d_safe`.

---

## Related Repositories and Citation

- **[`abdulmumeen-abdullahi/reconfigurable_UKF`](https://github.com/abdulmumeen-abdullahi/reconfigurable_UKF):** Core ROS 2 package (`ukf_dt_sync`) providing the generalised $N$-DOF Unscented Kalman Filter, delay injector, and RViz digital-twin ghost visualisation.

### Citation and Licence

This work is currently **under review for publication**. If you reference this workspace for academic or technical evaluation purposes, please cite the repository directly:

```bibtex
@software{abdulmumeen2026husky_ur5_dt_sync,
  author  = {Abdulmumeen, Abdullahi Olalekan and Bello, Abeeb Akorede},
  title   = {Uncertainty-Triggered, Latency-Aware Digital Twin Synchronisation for a Husky A200--UR5 Mobile Manipulator},
  year    = {2026},
  url     = {https://github.com/abdulmumeen-abdullahi/huskyUr5_ws},
  note    = {Research codebase associated with a manuscript under review}
}
```

**Licence:** Copyright © 2026 Abdullahi Olalekan Abdulmumeen. **All Rights Reserved.** No reuse, modification, or redistribution is permitted without prior written permission; see [`LICENSE`](LICENSE) for full terms. Third-party dependencies (`ukf_dt_sync`) and upstream robot/warehouse assets retain their own respective licences.
