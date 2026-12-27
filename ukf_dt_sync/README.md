# `ukf_dt_sync` — Reconfigurable N-DOF UKF State Estimation

[![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros)](https://docs.ros.org/)
[![Python 3](https://img.shields.io/badge/Python-3.x-3776AB?logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-All_Rights_Reserved-red.svg)](../LICENSE)

> **Academic Embargo Notice:** The core mathematical formulations, adaptive covariance mechanisms, and quantitative benchmark results for this estimator are currently under peer review. Full algorithmic derivations and evaluation summaries will be added upon publication.

## Overview
`ukf_dt_sync` is a generalized, hardware-agnostic ROS 2 package providing a reconfigurable Unscented Kalman Filter (UKF) backend for robotic joint-state estimation under severe observation latency. It dynamically scales to any $N$-DOF manipulator via YAML configuration, decoupling the estimator from robot-specific URDFs and hardware drivers.

Within this workspace (`huskyUr5_ws`), `ukf_dt_sync` is **vendored directly under `src/ukf_dt_sync`** as the joint-state estimation and covariance-propagation backend for coupled mobile-manipulator (Clearpath Husky A200 + 6-DOF UR5) digital-twin synchronization experiments. For full workspace setup and end-to-end simulation bringup, see the [workspace README](https://github.com/abdulmumeen-abdullahi/huskyUr5_ws/blob/main/README.md). This directory holds the adapted snapshot taken from the upstream [`reconfigurable_UKF`](https://github.com/abdulmumeen-abdullahi/reconfigurable_UKF).

## Core Features
* **$N$-DOF Generalization:** Scales state vectors and covariance matrices from a single `dof` parameter without source code edits.
* **Latency Compensation:** Fuses delayed joint feedback with control-aware forward prediction to estimate real-time joint states.
* **Real-Time Uncertainty Propagation:** Publishes extrapolated joint-position covariance (`/ukf_cov`) and Normalized Innovation Squared metrics (`/ukf_nis`) alongside state estimates.
* **Hardware-Agnostic Interface:** Decoupled from specific robot URDFs, MoveIt configurations, and hardware drivers.
* **Clean Experimental Logging:** Exports benchmark CSVs and time-series logs to a configurable external directory.

## Node Architecture
1. **`trajectory_executor`**: Sends reference joint trajectories to the configured manipulator action server.
2. **`injector`**: Applies configurable synthetic latency profiles for robustness benchmarking.
3. **`ukf_predictor`**: Wraps the core `ukf.py` filter engine. Fuses delayed joint-position feedback with buffered controller reference velocities (`JointTrajectoryControllerState`), outputs forward-predicted joint states (`/predicted_joint_states`), propagates extrapolated covariance (`/ukf_cov`) using `F_ext`/`Q_ext`, and publishes NIS consistency diagnostics (`/ukf_nis`).
4. **`data_logger`**: Samples ground-truth, delayed baseline, and UKF-predicted states at 10 Hz synchronized to `/clock` for `duration_s`. Writes per-joint RMSE, MAE, and $\chi^2$ NIS metrics to `UKF_pred_results.csv`, `UKF_nis_results.csv`, and `timeseries/<scenario>_s<seed>.csv`.

### Key Interfaces (UR5 Workspace Configuration)

| Topic / Action | Role |
| :--- | :--- |
| `/joint_states` | Raw manipulator joint feedback (input to delay injection) |
| `/ur_arm_controller/controller_state` | Reference velocities (`JointTrajectoryControllerState`) for the control-aware process model |
| `/ur_arm_controller/follow_joint_trajectory` | Action server (`FollowJointTrajectory`) driven by `trajectory_executor` |
| `/clock` | Simulation time source for `data_logger` |
| `/predicted_joint_states` | Forward-predicted real-time joint positions and velocities |
| `/ukf_cov` | Extrapolated joint-position covariance matrix for downstream uncertainty fusion |
| `/ukf_nis` | Normalized Innovation Squared (NIS) consistency metric |

## Build & Standalone Usage

### Prerequisites
* ROS 2 Jazzy
* Python 3.x with `numpy`, `scipy`, and `pandas`

### Build Within `huskyUr5_ws`
From the workspace root (`huskyUr5_ws/`):

```bash
colcon build --packages-select ukf_dt_sync --symlink-install
source install/setup.bash
```

*(Omit `--packages-select ukf_dt_sync` to build the full workspace.)*

### Launch the Estimation Pipeline
```bash
ros2 launch ukf_dt_sync ukf_pipeline.launch.py
```

Running full experiments requires bringing up the robot simulation and controllers from the companion packages in this workspace (e.g., `husky_ur5_gazebo`, `husky_ur5_estimation`, and `husky_ur5_uncertainty`).

## Configuration
Edit `config/default_config.yaml` (or pass a custom YAML parameter file) to match your manipulator and trial setup:

| Parameter | Description |
| :--- | :--- |
| `dof` | Number of manipulator joints ($N$; set to `6` for the UR5 arm). |
| `joint_names` | Ordered list of $N$ joint names matching `/joint_states`. |
| `controller_action_topic` | `FollowJointTrajectory` action server topic (default for UR5: `/ur_arm_controller/follow_joint_trajectory`). |
| `controller_state_topic` | `JointTrajectoryControllerState` topic supplying reference velocities (default for UR5: `/ur_arm_controller/controller_state`). |
| `duration_s` | Trial logging duration in `/clock` seconds (default `140.0` for mobile-manipulator runs). |
| `profile` / `scenario` / `seed` | Delay profile (`constant`, `jitter`, `burst`), scenario label, and random seed written to output CSVs. |
| `results_output_dir` | Destination directory for aggregated CSVs and `timeseries/` logs (kept outside Git history). |

## License
**Licence:** Copyright © 2026 Abdullahi Olalekan Abdulmumeen. **All Rights Reserved.** No reuse, modification, or redistribution is permitted without prior written permission; see [`LICENSE`](LICENSE) for full terms. 