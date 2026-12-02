# Uncertainty-Triggered, Latency-Aware Digital Twin Synchronisation for a Husky A200–UR5 Mobile Manipulator

[![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros&logoColor=white)](https://docs.ros.org/)
[![Gazebo](https://img.shields.io/badge/Simulation-Gazebo-F58025?logo=gazebo&logoColor=white)](https://gazebosim.org/)
[![MoveIt 2](https://img.shields.io/badge/Motion_Planning-MoveIt_2-009688)](https://moveit.ros.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![External UKF](https://img.shields.io/badge/Estimator-reconfigurable__UKF-6E40C9)](https://github.com/abdulmumeen-abdullahi/reconfigurable_UKF)

A ROS 2 simulation and state-estimation workspace for a **Clearpath Husky A200** mobile base equipped with a **Universal Robots UR5** 6-DOF manipulator operating in an indoor warehouse environment. This repository houses the robot descriptions, Gazebo warehouse worlds, MoveIt 2 motion-planning configurations, an external Unscented Kalman Filter (`ukf_dt_sync`) for delayed manipulator joint estimation, an Extended Kalman Filter (`husky_ur5_estimation`) for delayed/corrupted mobile base localisation, and empirical latency benchmark datasets supporting an uncertainty-triggered, latency-aware digital twin synchronisation framework.

![Husky A200–UR5 Mobile Manipulator in Gazebo Warehouse](<img width="1920" height="1080" alt="Screenshot from 2026-12-02 13-59-44" src="https://github.com/user-attachments/assets/132915ca-64da-44fc-8bfe-6ff59f57effe" />
)

---

## Table of Contents

- [Research Objective & System Architecture](#research-objective--system-architecture)
- [Repository Architecture](#repository-architecture)
- [Prerequisites](#prerequisites)
- [Workspace Installation & Build](#workspace-installation--build)
- [Running Simulations & Pipelines](#running-simulations--pipelines)
- [Latency & State-Estimation Benchmarks](#latency--state-estimation-benchmarks)
- [Related Repositories](#related-repositories)


---


## Research Objective & System Architecture

This repository implements an **uncertainty-triggered, latency-aware digital twin synchronisation framework** for a simulated mobile manipulator (**Clearpath Husky A200** mobile base + **Universal Robots UR5** 6-DOF arm) operating in an indoor Gazebo warehouse environment alongside a remote edge digital twin.

### System Layers & Implementation Status

1. **Manipulator State Estimator (`ukf_dt_sync`) — *Completed*:** Compensates for delayed and noisy joint-state feedback on the 6-DOF UR5 manipulator using a reconfigurable $N$-DOF Unscented Kalman Filter ([`reconfigurable_UKF`](https://github.com/abdulmumeen-abdullahi/reconfigurable_UKF)), evaluated across 17 artificial communication delay horizons (`10 ms` to `5000 ms`).
2. **Mobile Manipulator Simulation Environment (`husky_ur5_description`, `husky_ur5_gazebo`, `husky_ur5_moveit_config`) — *Completed*:** Unified URDF/Xacro kinematic integration, `ros2_control` hardware interfaces, MoveIt 2 motion-planning configurations, and a multi-asset indoor Gazebo warehouse world (`clearpath_warehouse.sdf`).
3. **Mobile Base State Estimator (`husky_ur5_estimation`) — *Completed*:** Unicycle-model Extended Kalman Filter (`base_ekf.py`) with latency-buffered updates (`base_estimator_node.py`), configurable delay/noise/outlier injection (`base_sensor_sim.py`), and automated NIS/RMSE logging (`base_logger.py`) to fuse fast odometry with delayed, intermittent absolute position fixes.
4. **End-Effector Uncertainty Propagation & Supervisory Layer (`husky_ur5_uncertainty`, `husky_ur5_config`) — *Planned (Package Scaffolded)*:** Couples the planar base pose covariance and joint-space manipulator covariance through the mobile-manipulator kinematic Jacobian into a single world-frame end-effector uncertainty measure. A rule-based supervisory controller will monitor this uncertainty alongside Normalized Innovation Squared (NIS) consistency to select one of three actions:
   - **Continue:** Advance execution using local model predictions.
   - **Request:** Trigger a high-priority state or plan update from the remote digital twin.
   - **Halt:** Stop system execution when estimation uncertainty or innovation inconsistency breaches safety thresholds.

---

## Repository Architecture

External dependencies are decoupled via [`vcstool`](https://github.com/dirk-thomas/vcstool) (`deps.repos`) so core estimator updates remain version-pinned and reproducible.

```text
src/
├── deps.repos                     # vcstool manifest pinning external ukf_dt_sync
├── husky_ur5_description/         # Combined Husky A200 + UR5 URDF/Xacro, meshes & RViz configs
│   ├── launch/                    # Robot state publisher & visualization launch files
│   ├── meshes/                    # Visual (.dae) & collision (.stl) meshes for Husky & UR5
│   ├── rviz/                      # Robot model visualisation presets
│   └── urdf/                      # Modular Xacro definitions & ros2_control hardware tags
├── husky_ur5_estimation/          # Mobile base EKF, sensor fault simulator & telemetry logger
│   ├── config/                    # base_estimation.yaml (latency profiles, noise & EKF tuning)
│   ├── husky_ur5_estimation/      # base_ekf.py, base_estimator_node.py, base_sensor_sim.py, base_logger.py
│   ├── launch/                    # base_estimation.launch.py (bridge, sim, EKF & logger)
│   └── test/                      # pytest unit tests for EKF prediction, update & wrapping
├── husky_ur5_gazebo/              # Gazebo simulation worlds, warehouse models & spawners
│   ├── launch/                    # warehouse.launch.py, ur5_moveit_gazebo.launch.py, ur5_on_riser.launch.py
│   ├── models/                    # 13 custom SDF/DAE warehouse assets (shelves, pallets, boxes, walls)
│   └── worlds/                    # clearpath_warehouse.sdf, table_riser.world
├── husky_ur5_moveit_config/       # MoveIt 2 configuration for the full mobile manipulator
│   ├── config/                    # SRDF, joint limits, Pilz Cartesian limits, kinematics & controllers
│   └── launch/                    # move_group, RViz, demo & controller spawner launch files
├── ur5_moveit_config/             # Standalone MoveIt 2 configuration for isolated UR5 arm testing
│   ├── config/                    # UR5-only SRDF, kinematics, joint limits & ros2_control setup
│   └── launch/                    # Standalone MoveIt 2 launch suite
├── ukf_dt_sync/                   # [Imported via deps.repos] Reconfigurable N-DOF UKF pipeline
│   ├── config/                    # default_config.yaml (UKF process/measurement noise & delay params)
│   ├── launch/                    # ukf_pipeline.launch.py
│   ├── rviz/                      # ukf_ghosts.rviz (true vs. delayed vs. predicted state overlay)
│   └── ukf_dt_sync/               # ukf.py, ukf_predictor.py, injector.py, trajectory_executor.py, data_logger.py
└── experiment_results/            # Empirical manipulator UKF benchmark logs & analysis notebook
    ├── UKF_nis_results.csv        # Normalised Innovation Squared (NIS) consistency results
    ├── UKF_pred_results.csv       # Joint-state prediction error metrics across delay horizons
    ├── results_analysis.ipynb     # Jupyter notebook for statistical evaluation & plotting
    └── UKF_timeseries_plot/       # Raw time-series CSVs from 10ms to 5000ms
```

### Package Summary

| Package / Directory | Build Type | Description |
| :--- | :--- | :--- |
| **`husky_ur5_description`** | `ament_cmake` | Defines the kinematic chain (`huskyur5.urdf.xacro`) mounting the UR5 manipulator onto the Clearpath Husky A200 chassis, including collision geometries and `ros2_control` transmissions. |
| **`husky_ur5_estimation`** | `ament_python` | Implements a 3-state $(x, y, \psi)$ Extended Kalman Filter (`base_ekf.py`) with latency compensation (`base_estimator_node.py`), configurable delay/noise/outlier injection (`base_sensor_sim.py`), and automated NIS/RMSE telemetry logging (`base_logger.py`). |
| **`husky_ur5_gazebo`** | `ament_cmake` | Provides the indoor warehouse simulation (`clearpath_warehouse.sdf`), tabletop testbed (`table_riser.world`), 13 custom warehouse SDF models, and simulation launch scripts. |
| **`husky_ur5_moveit_config`** | `ament_cmake` | Configures MoveIt 2 motion planning, inverse kinematics, `ros2_controllers.yaml`, and Pilz industrial trajectory limits for the integrated Husky–UR5 system. |
| **`ur5_moveit_config`** | `ament_cmake` | Standalone MoveIt 2 package for the 6-DOF UR5 manipulator used to execute repeatable arm trajectories during isolated joint-delay experiments. |
| **`ukf_dt_sync`** | `ament_python` | Cloned via `deps.repos` from [`reconfigurable_UKF`](https://github.com/abdulmumeen-abdullahi/reconfigurable_UKF). Implements artificial latency injection (`injector.py`), $N$-DOF UKF forward prediction (`ukf_predictor.py`), RViz ghost visualisation, and automated CSV telemetry logging (`data_logger.py`). |
| **`experiment_results`** | Data / Analysis | Contains time-series trajectories, NIS consistency logs, prediction error summaries, and `results_analysis.ipynb` across 17 tested feedback delays. |

---

## Prerequisites

- **OS:** Ubuntu 24.04 LTS
- **Middleware:** ROS 2 (Jazzy) with `colcon` and `rosdep`
- **Simulator:** Gazebo (`gz sim`) & `ros_gz` bridge packages
- **Motion Planning:** MoveIt 2 (`moveit`, `pilz_industrial_motion_planner`, `ros2_control`, `ros2_controllers`)
- **Workspace Tooling & Analysis:** `python3-vcstool`, Python 3.12 (`numpy`, `scipy`, `pandas`, `matplotlib`, `jupyter`, `pytest`)

---

## Workspace Installation & Build


1. **Create a ROS 2 workspace and clone this repository as `src`:**

   ```bash
   mkdir -p ~/huskyUr5_ws
   cd ~/huskyUr5_ws
   git clone https://github.com/abdulmumeen-abdullahi/huskyUr5_ws.git src
   ```

2. **Import external dependencies (`ukf_dt_sync`) using `vcstool`:**

   ```bash
   sudo apt update && sudo apt install -y python3-vcstool
   cd ~/huskyUr5_ws
   vcs import src < src/deps.repos
   ```

3. **Install ROS package dependencies via `rosdep`:**

   ```bash
   cd ~/huskyUr5_ws
   rosdep update
   rosdep install --from-paths src --ignore-src -r -y
   ```

4. **Build the workspace and source the overlay:**

   ```bash
   cd ~/huskyUr5_ws
   colcon build --symlink-install
   source install/setup.bash
   ```

---

## Running Simulations & Pipelines

### 1. Spawn Husky A200 + UR5 in the Warehouse Gazebo Environment

Launches the Gazebo warehouse world (`clearpath_warehouse.sdf`), spawns the combined Husky A200–UR5 mobile manipulator, and initializes `ros2_control` joint broadcasters and controllers:

```bash
ros2 launch husky_ur5_gazebo warehouse.launch.py
```

Once spawned, command the mobile base in a separate terminal using either an automated continuous trajectory (for repeatable estimation runs) or manual keyboard teleoperation (`use_stamped_vel: true` requires `TwistStamped` messages on `/platform/cmd_vel`):

- Option A: Auto-drive the Husky along a continuous circular trajectory in a new terminal

```bash
# Source the environment in the new terminal
source install/setup.bash

# Auto-drive the mobile manipulator
ros2 topic pub -r 10 /platform/cmd_vel geometry_msgs/msg/TwistStamped \
  "{twist: {linear: {x: 0.3}, angular: {z: 0.2}}}"
```
OR

- Option B: Manual keyboard teleoperation (requires ros-jazzy-teleop-twist-keyboard)

```bash
# Source the environment in the new terminal
source install/setup.bash

# Drive (Teleoperate) the robot
ros2 run teleop_twist_keyboard teleop_twist_keyboard \
  --ros-args -r /cmd_vel:=/platform/cmd_vel -p stamped:=true
```


### 2. Launch UR5 + MoveIt 2 in Gazebo

For manipulator trajectory execution and MoveIt 2 integration in simulation:

```bash
# Full UR5 + MoveIt 2 + Gazebo simulation
ros2 launch husky_ur5_gazebo ur5_moveit_gazebo.launch.py

# Or standalone MoveIt 2 planning demo for the mobile manipulator
ros2 launch husky_ur5_moveit_config demo.launch.py
```

### 3. Run the Delayed Joint-State UKF Pipeline

Starts the latency injector, $N$-DOF UKF state predictor, trajectory executor, telemetry logger, and RViz ghost-state visualization (`ukf_ghosts.rviz`):

```bash
ros2 launch ukf_dt_sync ukf_pipeline.launch.py
```

### 4. Run the Mobile Base EKF Estimation Pipeline

With the Gazebo warehouse simulation (`warehouse.launch.py`) running in a separate terminal, start the Gazebo pose bridge (`/truth/pose_info`), sensor latency/corruption simulator (`base_sensor_sim`), latency-compensated EKF (`base_estimator`), and automated NIS/RMSE logger (`base_logger`):

```bash
# Launch with default parameters (husky_ur5_estimation/config/base_estimation.yaml)
ros2 launch husky_ur5_estimation base_estimation.launch.py

# Or override with a custom parameter file
ros2 launch husky_ur5_estimation base_estimation.launch.py config:=/path/to/custom_base.yaml
```

To execute the unit test suite for `base_ekf`:

```bash
colcon test --packages-select husky_ur5_estimation --event-handlers console_direct+
```

---

## Latency & State-Estimation Benchmarks

The `experiment_results/` directory archives the evaluation of the standalone manipulator UKF synchronisation pipeline under controlled feedback latency:

### Manipulator Joint-Space UKF (`experiment_results/`)

- **Tested Delay Horizons (`UKF_timeseries_plot/`):** 17 discrete feedback delay intervals spanning low-latency to severe communication degradation:
  `10 ms`, `50 ms`, `100 ms`, `300 ms`, `500 ms`, `700 ms`, `900 ms`, `1100 ms`, `1200 ms`, `1300 ms`, `1500 ms`, `2000 ms`, `2500 ms`, `3000 ms`, `3500 ms`, `4500 ms`, and `5000 ms`.
- **Filter Consistency (`UKF_nis_results.csv`):** Tracks Normalised Innovation Squared (NIS) statistics to quantify filter credibility and detect model-measurement divergence as latency increases.
- **Prediction Accuracy (`UKF_pred_results.csv`):** Summarises joint-space state estimation errors comparing delayed raw observations against UKF forward-predicted states.
- **Reproducing Figures & Metrics:**

  ```bash
  cd ~/huskyUr5_ws/src/experiment_results
  jupyter notebook results_analysis.ipynb
  ```

---

## Related Repositories

- **[`abdulmumeen-abdullahi/reconfigurable_UKF`](https://github.com/abdulmumeen-abdullahi/reconfigurable_UKF):** Core ROS 2 package (`ukf_dt_sync`) providing the generalised $N$-DOF Unscented Kalman Filter, delay injection node, and RViz digital twin ghost visualisation.
